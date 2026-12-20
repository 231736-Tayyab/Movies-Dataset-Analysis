<?php

declare(strict_types=1);

use App\App;
use App\CurlMlClient;
use App\Database;

require __DIR__ . '/../vendor/autoload.php';

$dbPath = getenv('DB_PATH') ?: __DIR__ . '/../var/app.sqlite';
if (!is_dir(dirname($dbPath))) {
    mkdir(dirname($dbPath), 0775, true);
}

$app = new App(
    Database::connect('sqlite:' . $dbPath),
    new CurlMlClient(getenv('ML_SERVICE_URL') ?: 'http://ml-service:5000'),
    getenv('CORS_ALLOWED_ORIGIN') ?: '*',
);

$headers = [];
foreach (getallheaders() as $name => $value) {
    $headers[strtolower((string) $name)] = (string) $value;
}

$response = $app->handle(
    $_SERVER['REQUEST_METHOD'] ?? 'GET',
    $_SERVER['REQUEST_URI'] ?? '/',
    $headers,
    (string) file_get_contents('php://input'),
);

http_response_code($response->status);
foreach ($response->headers as $name => $value) {
    header($name . ': ' . $value);
}
if ($response->status !== 204) {
    echo json_encode($response->body, JSON_UNESCAPED_SLASHES);
}
