<?php

declare(strict_types=1);

namespace App;

final class Response
{
    /**
     * @param array<string, mixed>|list<mixed> $body
     * @param array<string, string> $headers
     */
    public function __construct(
        public readonly int $status,
        public readonly array $body,
        public array $headers = [],
    ) {
    }

    /** @param array<string, mixed>|list<mixed> $body */
    public static function json(array $body, int $status = 200): self
    {
        return new self($status, $body, ['Content-Type' => 'application/json']);
    }

    public static function error(string $message, int $status): self
    {
        return self::json(['error' => $message], $status);
    }
}
