<?php
/**
 * Database configuration and `checks` table repository helpers.
 * Connects to MySQL on 127.0.0.1:3307 (user: root, empty password).
 */

define('DB_HOST', '127.0.0.1');
define('DB_PORT', 3307);
define('DB_USER', 'root');
define('DB_PASS', '');
define('DB_NAME', 'fake-news');
// Fallback to 'fake news' if an existing local setup uses a space instead of a hyphen
define('DB_FALLBACK_NAMES', [DB_NAME, 'fake news']);

/**
 * Return a shared PDO connection to the MySQL database containing the `checks` table.
 */
function get_db_connection(?string &$connectedDbName = null): PDO
{
    static $pdo = null;
    static $resolvedDb = null;

    if ($pdo instanceof PDO) {
        $connectedDbName = $resolvedDb;
        return $pdo;
    }

    $options = [
        PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION,
        PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
        PDO::ATTR_EMULATE_PREPARES => false,
        PDO::ATTR_TIMEOUT => 5,
    ];

    $lastException = null;

    foreach (DB_FALLBACK_NAMES as $candidateDb) {
        try {
            $dsn = sprintf(
                'mysql:host=%s;port=%d;dbname=%s;charset=utf8mb4',
                DB_HOST,
                DB_PORT,
                $candidateDb
            );
            $attempt = new PDO($dsn, DB_USER, DB_PASS, $options);
            $stmt = $attempt->query("SHOW TABLES LIKE 'checks'");
            if ($stmt && $stmt->fetchColumn() !== false) {
                $pdo = $attempt;
                $resolvedDb = $candidateDb;
                $connectedDbName = $resolvedDb;
                return $pdo;
            }
        } catch (PDOException $e) {
            $lastException = $e;
        }
    }

    foreach (DB_FALLBACK_NAMES as $candidateDb) {
        try {
            $dsn = sprintf(
                'mysql:host=%s;port=%d;dbname=%s;charset=utf8mb4',
                DB_HOST,
                DB_PORT,
                $candidateDb
            );
            $pdo = new PDO($dsn, DB_USER, DB_PASS, $options);
            $resolvedDb = $candidateDb;
            $connectedDbName = $resolvedDb;
            return $pdo;
        } catch (PDOException $e) {
            $lastException = $e;
        }
    }

    throw $lastException ?? new RuntimeException('Unable to connect to MySQL database.');
}

/**
 * Insert a verification result into the `checks` table.
 */
function save_check(
    PDO $pdo,
    string $inputType,
    string $inputValue,
    int $scorePercent,
    string $explanation,
    array $suggestions = [],
    string $engine = 'live_search_ml'
): int {
    $allowedTypes = ['claim', 'article', 'url', 'podcast'];
    $normalizedType = strtolower(trim($inputType));
    if (!in_array($normalizedType, $allowedTypes, true)) {
        $normalizedType = 'claim';
    }
    $normalizedType = substr($normalizedType, 0, 20);

    $clampedScore = max(0, min(100, $scorePercent));
    $summaryPayload = json_encode([
        'explanation' => $explanation,
        'fact_check_suggestions' => array_values($suggestions),
        'engine' => $engine !== '' ? $engine : 'live_search_ml',
    ], JSON_UNESCAPED_UNICODE | JSON_UNESCAPED_SLASHES);

    if ($summaryPayload === false) {
        $summaryPayload = $explanation;
    }

    $stmt = $pdo->prepare(
        'INSERT INTO checks (input_type, input_value, score_percent, summary)
         VALUES (:input_type, :input_value, :score_percent, :summary)'
    );
    $stmt->execute([
        ':input_type' => $normalizedType,
        ':input_value' => $inputValue,
        ':score_percent' => $clampedScore,
        ':summary' => $summaryPayload,
    ]);

    return (int)$pdo->lastInsertId();
}

/**
 * Delete a verification record from the `checks` table by its id.
 */
function delete_check(PDO $pdo, int $id): bool
{
    $stmt = $pdo->prepare('DELETE FROM checks WHERE id = :id');
    $stmt->execute([':id' => $id]);
    return $stmt->rowCount() > 0;
}

/**
 * Fetch the most recent verification records from the `checks` table.
 */
function get_recent_checks(PDO $pdo, int $limit = 15): array
{
    $safeLimit = max(1, min(100, $limit));
    $stmt = $pdo->prepare(
        'SELECT id, input_type, input_value, score_percent, summary, created_at
         FROM checks
         ORDER BY created_at DESC, id DESC
         LIMIT :limit'
    );
    $stmt->bindValue(':limit', $safeLimit, PDO::PARAM_INT);
    $stmt->execute();
    $rows = $stmt->fetchAll();

    foreach ($rows as &$row) {
        $row['parsed_summary'] = parse_stored_summary($row['summary'] ?? '');
    }
    unset($row);

    return $rows;
}

/**
 * Parse stored JSON summary or gracefully handle plain-text summaries.
 */
function parse_stored_summary(?string $rawSummary): array
{
    $rawSummary = (string)$rawSummary;
    if ($rawSummary !== '') {
        $decoded = json_decode($rawSummary, true);
        if (is_array($decoded) && isset($decoded['explanation'])) {
            return [
                'explanation' => (string)$decoded['explanation'],
                'suggestions' => is_array($decoded['fact_check_suggestions'] ?? null)
                    ? $decoded['fact_check_suggestions']
                    : (is_array($decoded['suggestions'] ?? null) ? $decoded['suggestions'] : []),
            ];
        }
    }

    return [
        'explanation' => $rawSummary,
        'suggestions' => [],
    ];
}
