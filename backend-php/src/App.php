<?php

declare(strict_types=1);

namespace App;

use PDO;

/**
 * PHP API gateway.
 *  - /api/auth/*        user registration, login, session lookup (handled in PHP)
 *  - /api/submissions   result submissions: PHP asks the ML service for a prediction and records it
 *  - /api/health        gateway + ML service health
 *  - any other /api/*   forwarded to the Python ADAF-Rec inference service (catalog, predict, adaf/...)
 */
final class App
{
    private const PROXY_PREFIXES = ['/api/catalog', '/api/predict', '/api/recommendations', '/api/adaf/'];

    public function __construct(
        private readonly PDO $db,
        private readonly MlClient $ml,
        private readonly string $allowedOrigin = '*',
    ) {
    }

    /**
     * @param array<string, string> $headers lower-cased header names
     */
    public function handle(string $method, string $uri, array $headers, string $rawBody): Response
    {
        $response = $this->route(strtoupper($method), $uri, $headers, $rawBody);
        $response->headers += [
            'Access-Control-Allow-Origin' => $this->allowedOrigin,
            'Access-Control-Allow-Methods' => 'GET, POST, OPTIONS',
            'Access-Control-Allow-Headers' => 'Content-Type, Authorization',
        ];
        return $response;
    }

    /** @param array<string, string> $headers */
    private function route(string $method, string $uri, array $headers, string $rawBody): Response
    {
        $path = (string) parse_url($uri, PHP_URL_PATH);
        if ($method === 'OPTIONS') {
            return new Response(204, []);
        }

        $body = [];
        if ($method === 'POST') {
            $decoded = json_decode($rawBody === '' ? '{}' : $rawBody, true);
            if (!is_array($decoded) || array_is_list($decoded) && $decoded !== []) {
                return Response::error('Request body must be a JSON object.', 400);
            }
            $body = $decoded;
        }

        return match (true) {
            $method === 'GET' && $path === '/api/health' => $this->health(),
            $method === 'POST' && $path === '/api/auth/register' => $this->register($body),
            $method === 'POST' && $path === '/api/auth/login' => $this->login($body),
            $method === 'GET' && $path === '/api/auth/me' => $this->withUser($headers, fn (array $u) => Response::json(['user' => $u])),
            $method === 'POST' && $path === '/api/submissions' => $this->withUser($headers, fn (array $u) => $this->submit($u, $body)),
            $method === 'GET' && $path === '/api/submissions' => $this->withUser($headers, fn (array $u) => $this->listSubmissions($u)),
            $this->isProxied($path) => $this->proxy($method, $uri, $method === 'POST' ? $body : null),
            default => Response::error('Not found.', 404),
        };
    }

    private function health(): Response
    {
        $ml = $this->ml->request('GET', '/api/health');
        return Response::json([
            'status' => $ml['status'] === 200 ? 'ok' : 'degraded',
            'gateway' => 'php-' . PHP_VERSION,
            'ml_service' => $ml['status'] === 200 ? $ml['body'] : ['status' => 'down'],
        ], $ml['status'] === 200 ? 200 : 503);
    }

    /** @param array<string, mixed> $b */
    private function register(array $b): Response
    {
        $email = is_string($b['email'] ?? null) ? strtolower(trim($b['email'])) : '';
        $name = is_string($b['name'] ?? null) ? trim($b['name']) : '';
        $password = is_string($b['password'] ?? null) ? $b['password'] : '';
        $mlUser = $b['movielens_user_id'] ?? 1;

        if (!filter_var($email, FILTER_VALIDATE_EMAIL)) {
            return Response::error('A valid email is required.', 400);
        }
        if ($name === '' || strlen($password) < 8) {
            return Response::error('name is required and password must be at least 8 characters.', 400);
        }
        if (!is_int($mlUser) || $mlUser < 1 || $mlUser > 943) {
            return Response::error('movielens_user_id must be an integer between 1 and 943.', 400);
        }
        $exists = $this->db->prepare('SELECT 1 FROM users WHERE email = ?');
        $exists->execute([$email]);
        if ($exists->fetchColumn()) {
            return Response::error('Email is already registered.', 409);
        }
        $stmt = $this->db->prepare('INSERT INTO users (email, name, password_hash, movielens_user_id, created_at) VALUES (?, ?, ?, ?, ?)');
        $stmt->execute([$email, $name, password_hash($password, PASSWORD_DEFAULT), $mlUser, gmdate('c')]);
        $id = (int) $this->db->lastInsertId();

        return Response::json(['user' => $this->publicUser($id), 'token' => $this->issueToken($id)], 201);
    }

    /** @param array<string, mixed> $b */
    private function login(array $b): Response
    {
        $email = is_string($b['email'] ?? null) ? strtolower(trim($b['email'])) : '';
        $password = is_string($b['password'] ?? null) ? $b['password'] : '';
        $stmt = $this->db->prepare('SELECT id, password_hash FROM users WHERE email = ?');
        $stmt->execute([$email]);
        $row = $stmt->fetch();
        if (!is_array($row) || !password_verify($password, (string) $row['password_hash'])) {
            return Response::error('Invalid email or password.', 401);
        }
        $id = (int) $row['id'];
        return Response::json(['user' => $this->publicUser($id), 'token' => $this->issueToken($id)]);
    }

    /**
     * @param array<string, string> $headers
     * @param callable(array<string, mixed>): Response $next
     */
    private function withUser(array $headers, callable $next): Response
    {
        $auth = $headers['authorization'] ?? '';
        if (!preg_match('/^Bearer\s+([a-f0-9]{64})$/i', $auth, $m)) {
            return Response::error('Missing or malformed bearer token.', 401);
        }
        $stmt = $this->db->prepare('SELECT user_id FROM sessions WHERE token = ?');
        $stmt->execute([$m[1]]);
        $userId = $stmt->fetchColumn();
        if ($userId === false) {
            return Response::error('Invalid or expired session.', 401);
        }
        return $next($this->publicUser((int) $userId));
    }

    /**
     * @param array<string, mixed> $user
     * @param array<string, mixed> $b
     */
    private function submit(array $user, array $b): Response
    {
        $movieId = $b['movie_id'] ?? null;
        if (!is_int($movieId) || $movieId < 1) {
            return Response::error('movie_id must be a positive integer.', 400);
        }
        $ml = $this->ml->request('POST', '/api/predict', [
            'user_id' => $user['movielens_user_id'],
            'movie_id' => $movieId,
        ]);
        if ($ml['status'] !== 200) {
            return Response::json($ml['body'], $ml['status']);
        }
        $p = $ml['body'];
        $title = (string) ($p['movie']['title'] ?? '');
        $rating = (float) ($p['predicted_rating'] ?? 0);
        $likes = (bool) ($p['likely_to_like'] ?? false);
        $stmt = $this->db->prepare('INSERT INTO submissions (user_id, movie_id, movie_title, predicted_rating, likely_to_like, created_at) VALUES (?, ?, ?, ?, ?, ?)');
        $stmt->execute([$user['id'], $movieId, $title, $rating, $likes ? 1 : 0, gmdate('c')]);

        return Response::json(['submission' => [
            'id' => (int) $this->db->lastInsertId(),
            'movie_id' => $movieId,
            'movie_title' => $title,
            'predicted_rating' => $rating,
            'likely_to_like' => $likes,
        ]], 201);
    }

    /** @param array<string, mixed> $user */
    private function listSubmissions(array $user): Response
    {
        $stmt = $this->db->prepare('SELECT id, movie_id, movie_title, predicted_rating, likely_to_like, created_at FROM submissions WHERE user_id = ? ORDER BY id DESC');
        $stmt->execute([$user['id']]);
        $rows = array_map(static function (array $r): array {
            $r['id'] = (int) $r['id'];
            $r['movie_id'] = (int) $r['movie_id'];
            $r['predicted_rating'] = (float) $r['predicted_rating'];
            $r['likely_to_like'] = (bool) $r['likely_to_like'];
            return $r;
        }, $stmt->fetchAll());
        return Response::json(['submissions' => $rows]);
    }

    private function isProxied(string $path): bool
    {
        foreach (self::PROXY_PREFIXES as $prefix) {
            if ($path === $prefix || str_starts_with($path, $prefix)) {
                return true;
            }
        }
        return false;
    }

    /** @param array<string, mixed>|null $body */
    private function proxy(string $method, string $uri, ?array $body): Response
    {
        if (!in_array($method, ['GET', 'POST'], true)) {
            return Response::error('Method not allowed.', 405);
        }
        $res = $this->ml->request($method, $uri, $body);
        return Response::json($res['body'], $res['status']);
    }

    private function issueToken(int $userId): string
    {
        $token = bin2hex(random_bytes(32));
        $this->db->prepare('INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)')
            ->execute([$token, $userId, gmdate('c')]);
        return $token;
    }

    /** @return array<string, mixed> */
    private function publicUser(int $id): array
    {
        $stmt = $this->db->prepare('SELECT id, email, name, movielens_user_id FROM users WHERE id = ?');
        $stmt->execute([$id]);
        $row = (array) $stmt->fetch();
        $row['id'] = (int) $row['id'];
        $row['movielens_user_id'] = (int) $row['movielens_user_id'];
        return $row;
    }
}
