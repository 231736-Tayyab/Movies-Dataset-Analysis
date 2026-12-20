<?php

declare(strict_types=1);

namespace App;

/** Talks to the Python ADAF-Rec inference microservice over the Docker network. */
interface MlClient
{
    /**
     * @param array<string, mixed>|null $json
     * @return array{status: int, body: array<string, mixed>|list<mixed>}
     */
    public function request(string $method, string $pathWithQuery, ?array $json = null): array;
}
