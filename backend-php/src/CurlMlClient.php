<?php

declare(strict_types=1);

namespace App;

final class CurlMlClient implements MlClient
{
    public function __construct(private readonly string $baseUrl, private readonly int $timeout = 60)
    {
    }

    public function request(string $method, string $pathWithQuery, ?array $json = null): array
    {
        $ch = curl_init(rtrim($this->baseUrl, '/') . $pathWithQuery);
        $headers = ['Accept: application/json'];
        $options = [
            CURLOPT_CUSTOMREQUEST => $method,
            CURLOPT_RETURNTRANSFER => true,
            CURLOPT_TIMEOUT => $this->timeout,
        ];
        if ($json !== null) {
            $options[CURLOPT_POSTFIELDS] = json_encode($json, JSON_THROW_ON_ERROR);
            $headers[] = 'Content-Type: application/json';
        }
        $options[CURLOPT_HTTPHEADER] = $headers;
        curl_setopt_array($ch, $options);

        $raw = curl_exec($ch);
        $status = (int) curl_getinfo($ch, CURLINFO_RESPONSE_CODE);
        $error = curl_error($ch);
        curl_close($ch);

        if (!is_string($raw) || $status === 0) {
            return ['status' => 502, 'body' => ['error' => 'ML service unreachable: ' . $error]];
        }
        $decoded = json_decode($raw, true);
        if (!is_array($decoded)) {
            return ['status' => 502, 'body' => ['error' => 'ML service returned a non-JSON response.']];
        }
        return ['status' => $status, 'body' => $decoded];
    }
}
