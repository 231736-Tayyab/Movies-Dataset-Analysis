<?php

declare(strict_types=1);

namespace Tests;

use App\App;
use App\Database;
use App\MlClient;
use PDO;
use PHPUnit\Framework\TestCase;

final class FakeMl implements MlClient
{
    /** @var list<array{string, string, array<string, mixed>|null}> */
    public array $calls = [];

    public function request(string $method, string $pathWithQuery, ?array $json = null): array
    {
        $this->calls[] = [$method, $pathWithQuery, $json];
        return match ($pathWithQuery) {
            '/api/health' => ['status' => 200, 'body' => ['status' => 'ok', 'model' => 'SVD']],
            '/api/predict' => ['status' => 200, 'body' => [
                'predicted_rating' => 4.31,
                'likely_to_like' => true,
                'movie' => ['movie_id' => $json['movie_id'] ?? 0, 'title' => 'Star Wars'],
            ]],
            default => ['status' => 200, 'body' => ['proxied' => $pathWithQuery]],
        };
    }
}

final class AppTest extends TestCase
{
    private App $app;
    private FakeMl $ml;

    protected function setUp(): void
    {
        $this->ml = new FakeMl();
        $this->app = new App(Database::connect('sqlite::memory:'), $this->ml, 'http://localhost:4200');
    }

    /** @param array<string, mixed> $body */
    private function post(string $path, array $body, string $token = ''): \App\Response
    {
        $headers = $token === '' ? [] : ['authorization' => 'Bearer ' . $token];
        return $this->app->handle('POST', $path, $headers, (string) json_encode($body));
    }

    private function register(): string
    {
        $res = $this->post('/api/auth/register', [
            'email' => 'ada@example.com', 'name' => 'Ada', 'password' => 'secret123', 'movielens_user_id' => 42,
        ]);
        self::assertSame(201, $res->status);
        return (string) $res->body['token'];
    }

    public function testHealthReportsMlService(): void
    {
        $res = $this->app->handle('GET', '/api/health', [], '');
        self::assertSame(200, $res->status);
        self::assertSame('ok', $res->body['status']);
    }

    public function testCorsHeadersAndPreflight(): void
    {
        $res = $this->app->handle('OPTIONS', '/api/catalog', [], '');
        self::assertSame(204, $res->status);
        self::assertSame('http://localhost:4200', $res->headers['Access-Control-Allow-Origin']);
        self::assertStringContainsString('Authorization', $res->headers['Access-Control-Allow-Headers']);
    }

    public function testRegisterLoginAndMe(): void
    {
        $this->register();
        $login = $this->post('/api/auth/login', ['email' => 'ADA@example.com', 'password' => 'secret123']);
        self::assertSame(200, $login->status);
        $me = $this->app->handle('GET', '/api/auth/me', ['authorization' => 'Bearer ' . $login->body['token']], '');
        self::assertSame(200, $me->status);
        self::assertSame(42, $me->body['user']['movielens_user_id']);
        self::assertArrayNotHasKey('password_hash', $me->body['user']);
    }

    public function testDuplicateRegistrationRejected(): void
    {
        $this->register();
        $res = $this->post('/api/auth/register', ['email' => 'ada@example.com', 'name' => 'A', 'password' => 'secret123']);
        self::assertSame(409, $res->status);
    }

    public function testValidationAndBadLogin(): void
    {
        self::assertSame(400, $this->post('/api/auth/register', ['email' => 'nope', 'name' => 'x', 'password' => 'secret123'])->status);
        self::assertSame(400, $this->post('/api/auth/register', ['email' => 'a@b.co', 'name' => 'x', 'password' => 'short'])->status);
        self::assertSame(401, $this->post('/api/auth/login', ['email' => 'x@y.z', 'password' => 'whatever1'])->status);
        self::assertSame(400, $this->app->handle('POST', '/api/auth/login', [], 'not json')->status);
    }

    public function testSubmissionRequiresAuthAndUsesMlPrediction(): void
    {
        self::assertSame(401, $this->post('/api/submissions', ['movie_id' => 50])->status);
        $token = $this->register();
        $res = $this->post('/api/submissions', ['movie_id' => 50], $token);
        self::assertSame(201, $res->status);
        self::assertSame(4.31, $res->body['submission']['predicted_rating']);
        self::assertSame(['POST', '/api/predict', ['user_id' => 42, 'movie_id' => 50]], end($this->ml->calls));

        $list = $this->app->handle('GET', '/api/submissions', ['authorization' => 'Bearer ' . $token], '');
        self::assertCount(1, $list->body['submissions']);
        self::assertTrue($list->body['submissions'][0]['likely_to_like']);
    }

    public function testResearchEndpointsAreProxiedWithQuery(): void
    {
        $res = $this->app->handle('GET', '/api/adaf/demand?segment=1&limit=5', [], '');
        self::assertSame('/api/adaf/demand?segment=1&limit=5', $res->body['proxied']);
        self::assertSame(404, $this->app->handle('GET', '/api/unknown', [], '')->status);
    }

    public function testMigrationIsIdempotent(): void
    {
        $pdo = new PDO('sqlite::memory:');
        Database::migrate($pdo);
        Database::migrate($pdo);
        self::assertSame(3, (int) $pdo->query("SELECT count(*) FROM sqlite_master WHERE type='table' AND name != 'sqlite_sequence'")->fetchColumn());
    }
}
