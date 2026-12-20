<?php
/**
 * Fake News Detection Web Application — Main Entry Point
 * Supports news claims, articles, URLs, and podcast transcripts/links
 * with Gemini Search Grounding and Live Web Search + Python ML verification.
 */

session_start();
require_once __DIR__ . '/db.php';

const OUT_OF_SCOPE_MSG = 'This feature is not available here. Please enter a news claim, article, or link to verify.';

if (empty($_SESSION['csrf_token'])) {
    $_SESSION['csrf_token'] = bin2hex(random_bytes(24));
}
$csrfToken = $_SESSION['csrf_token'];

function e(string $value): string
{
    return htmlspecialchars($value, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8');
}

function load_gemini_api_key(): string
{
    $envKey = trim((string)(getenv('GEMINI_API_KEY') ?: ''));
    if ($envKey !== '') {
        return $envKey;
    }

    $envFile = __DIR__ . DIRECTORY_SEPARATOR . '.env';
    if (!is_file($envFile) || !is_readable($envFile)) {
        return '';
    }

    $lines = file($envFile, FILE_IGNORE_NEW_LINES | FILE_SKIP_EMPTY_LINES);
    if (!is_array($lines)) {
        return '';
    }

    foreach ($lines as $line) {
        $trimmed = trim($line);
        if ($trimmed === '' || str_starts_with($trimmed, '#') || !str_contains($trimmed, '=')) {
            continue;
        }
        [$k, $v] = explode('=', $trimmed, 2);
        if (trim($k) === 'GEMINI_API_KEY') {
            return trim($v, " \t\n\r\0\x0B\"'");
        }
    }

    return '';
}

function truncate_text(string $text, int $maxLength = 120): string
{
    $clean = trim((string)preg_replace('/\s+/', ' ', $text));
    if (function_exists('mb_strlen') && function_exists('mb_substr')) {
        if (mb_strlen($clean, 'UTF-8') <= $maxLength) {
            return $clean;
        }
        return mb_substr($clean, 0, $maxLength - 3, 'UTF-8') . '...';
    }
    if (strlen($clean) <= $maxLength) {
        return $clean;
    }
    return substr($clean, 0, $maxLength - 3) . '...';
}

function score_tone_class(int $score): string
{
    if ($score >= 70) {
        return 'tone-high';
    }
    if ($score >= 45) {
        return 'tone-mid';
    }
    return 'tone-low';
}

function score_label(int $score): string
{
    if ($score >= 70) {
        return 'Higher Credibility Signal';
    }
    if ($score >= 45) {
        return 'Mixed / Needs Verification';
    }
    return 'Low Credibility Signal';
}

function format_engine_label(string $engine): string
{
    return match ($engine) {
        'gemini_search_grounding' => 'Gemini API + Google Search Grounding',
        'gemini_live_grounded' => 'Gemini API + Live Web & Fact-Check Grounding',
        'live_search_ml' => 'Live Web Search + Fact-Check & Python ML',
        'offline_ml_heuristics' => 'Python ML + Credibility Heuristics',
        default => 'Verification Engine',
    };
}

function render_suggestion_html(string $tip): string
{
    $pattern = '#https?://[^\s<>"]+#i';
    $parts = preg_split($pattern, $tip, -1, PREG_SPLIT_OFFSET_CAPTURE);
    if (!is_array($parts) || !preg_match_all($pattern, $tip, $matches, PREG_OFFSET_CAPTURE)) {
        return e($tip);
    }

    $html = '';
    $cursor = 0;
    foreach ($matches[0] as $match) {
        $rawUrl = $match[0];
        $offset = (int)$match[1];
        if ($offset > $cursor) {
            $html .= e(substr($tip, $cursor, $offset - $cursor));
        }

        $cleanUrl = rtrim($rawUrl, '.,;:!?)');
        $trailing = substr($rawUrl, strlen($cleanUrl));

        if (filter_var($cleanUrl, FILTER_VALIDATE_URL)) {
            $escapedUrl = e($cleanUrl);
            $html .= '<a href="' . $escapedUrl . '" target="_blank" rel="noopener noreferrer">' . $escapedUrl . '</a>';
        } else {
            $html .= e($cleanUrl);
        }
        if ($trailing !== '') {
            $html .= e($trailing);
        }

        $cursor = $offset + strlen($rawUrl);
    }

    if ($cursor < strlen($tip)) {
        $html .= e(substr($tip, $cursor));
    }

    return $html;
}

function resolve_python_executable(): string
{
    $candidates = [
        getenv('PYTHON_EXECUTABLE') ?: '',
        'C:\\Users\\USER\\AppData\\Local\\Programs\\Python\\Python313Runtime\\python.exe',
        __DIR__ . DIRECTORY_SEPARATOR . '.venv' . DIRECTORY_SEPARATOR . 'Scripts' . DIRECTORY_SEPARATOR . 'python.exe',
        __DIR__ . DIRECTORY_SEPARATOR . 'venv' . DIRECTORY_SEPARATOR . 'Scripts' . DIRECTORY_SEPARATOR . 'python.exe',
        'C:\\Users\\USER\\AppData\\Local\\Python\\bin\\python.exe',
        'C:\\Python314\\python.exe',
        'C:\\Python313\\python.exe',
        'C:\\Python312\\python.exe',
        'C:\\Python311\\python.exe',
    ];

    foreach ($candidates as $path) {
        if ($path !== '' && is_file($path)) {
            return $path;
        }
    }

    return 'python';
}

/**
 * Invoke a Python verifier script cleanly via shell_exec() with a UTF-8 temp file.
 */
function run_python_verifier(string $scriptName, string $content, string $inputType = 'auto', string $geminiApiKey = ''): array
{
    $scriptPath = __DIR__ . DIRECTORY_SEPARATOR . $scriptName;
    if (!is_file($scriptPath)) {
        return [
            'status' => 'error',
            'explanation' => "Verification script {$scriptName} was not found.",
        ];
    }

    $tmpFile = tempnam(sys_get_temp_dir(), 'fnv_');
    if ($tmpFile === false) {
        return [
            'status' => 'error',
            'explanation' => 'Unable to create temporary input file for verification.',
        ];
    }

    $written = file_put_contents($tmpFile, $content);
    if ($written === false) {
        @unlink($tmpFile);
        return [
            'status' => 'error',
            'explanation' => 'Unable to write submission text for verification.',
        ];
    }

    $allowedTypes = ['auto', 'claim', 'article', 'url', 'podcast'];
    $safeType = in_array($inputType, $allowedTypes, true) ? $inputType : 'auto';
    $pythonBin = resolve_python_executable();

    putenv('PYTHONIOENCODING=utf-8');
    if ($geminiApiKey !== '') {
        putenv('GEMINI_API_KEY=' . $geminiApiKey);
    }

    $command = escapeshellarg($pythonBin)
        . ' ' . escapeshellarg($scriptPath)
        . ' --file ' . escapeshellarg($tmpFile)
        . ' --type ' . escapeshellarg($safeType)
        . ' 2>&1';

    $rawOutput = shell_exec($command);
    @unlink($tmpFile);

    if (!is_string($rawOutput) || trim($rawOutput) === '') {
        return [
            'status' => 'error',
            'explanation' => 'Python verification engine returned no output. Check Python and required packages.',
        ];
    }

    $trimmed = trim($rawOutput);
    $decoded = json_decode($trimmed, true);

    if (!is_array($decoded)) {
        $lines = preg_split('/\r?\n/', $trimmed);
        if (is_array($lines)) {
            for ($i = count($lines) - 1; $i >= 0; $i--) {
                $candidate = json_decode(trim($lines[$i]), true);
                if (is_array($candidate) && isset($candidate['status'])) {
                    $decoded = $candidate;
                    break;
                }
            }
        }
    }

    if (!is_array($decoded) || !isset($decoded['status'])) {
        return [
            'status' => 'error',
            'explanation' => 'Unexpected verifier response: ' . truncate_text($trimmed, 240),
        ];
    }

    return $decoded;
}

$geminiApiKey = load_gemini_api_key();
$geminiConfigured = $geminiApiKey !== '';

$submittedInput = '';
$submittedType = 'auto';
$submittedEngine = 'auto';
$result = null;
$errorMessage = '';
$dbWarning = '';

if ($_SERVER['REQUEST_METHOD'] === 'POST') {
    $postedToken = (string)($_POST['csrf_token'] ?? '');
    if (!hash_equals($csrfToken, $postedToken)) {
        $errorMessage = 'Invalid form token. Please reload the page and try again.';
    } else {
        $action = (string)($_POST['action'] ?? '');

        if ($action === 'delete') {
            $deleteId = filter_input(INPUT_POST, 'id', FILTER_VALIDATE_INT);
            if ($deleteId !== false && $deleteId !== null) {
                try {
                    $pdo = get_db_connection();
                    if (delete_check($pdo, (int)$deleteId)) {
                        $dbWarning = 'Verification history entry deleted.';
                    } else {
                        $dbWarning = 'No history entry found to delete.';
                    }
                } catch (Throwable $e) {
                    $dbWarning = 'Could not delete history entry: ' . $e->getMessage();
                }
            } else {
                $dbWarning = 'Invalid history entry id.';
            }
        } else {
            $submittedInput = trim((string)($_POST['content'] ?? ''));
            $submittedType = (string)($_POST['input_type'] ?? 'auto');
            $submittedEngine = (string)($_POST['engine'] ?? 'auto');

            if ($submittedInput === '') {
            $result = [
                'status' => 'out_of_scope',
                'accuracy_score' => 0,
                'explanation' => OUT_OF_SCOPE_MSG,
                'suggestions' => [],
            ];
        } else {
            if ($submittedEngine === 'gemini') {
                $verification = run_python_verifier('verify_gemini.py', $submittedInput, $submittedType, $geminiApiKey);
            } elseif ($submittedEngine === 'live') {
                $verification = run_python_verifier('verify.py', $submittedInput, $submittedType);
            } else {
                // Auto mode: prefer Gemini Search Grounding when key is configured, otherwise Live Web Search + ML
                if ($geminiConfigured) {
                    $verification = run_python_verifier('verify_gemini.py', $submittedInput, $submittedType, $geminiApiKey);
                    if (($verification['status'] ?? '') === 'error') {
                        $verification = run_python_verifier('verify.py', $submittedInput, $submittedType);
                    }
                } else {
                    $verification = run_python_verifier('verify.py', $submittedInput, $submittedType);
                }
            }

            if (($verification['status'] ?? '') === 'error') {
                $errorMessage = (string)($verification['explanation'] ?? 'Verification failed.');
            } elseif (($verification['status'] ?? '') === 'out_of_scope') {
                $result = [
                    'status' => 'out_of_scope',
                    'accuracy_score' => 0,
                    'explanation' => (string)($verification['explanation'] ?? OUT_OF_SCOPE_MSG),
                    'suggestions' => [],
                ];
            } else {
                $score = max(0, min(100, (int)($verification['accuracy_score'] ?? 50)));
                $explanation = (string)($verification['explanation'] ?? '');
                $suggestions = is_array($verification['suggestions'] ?? null) ? $verification['suggestions'] : [];
                $storedType = (string)($verification['input_type'] ?? 'claim');
                $usedEngine = (string)($verification['engine'] ?? 'live_search_ml');

                $result = [
                    'status' => 'ok',
                    'input_type' => $storedType,
                    'engine' => $usedEngine,
                    'accuracy_score' => $score,
                    'explanation' => $explanation,
                    'suggestions' => $suggestions,
                ];

                try {
                    $pdo = get_db_connection();
                    save_check($pdo, $storedType, $submittedInput, $score, $explanation, $suggestions, $usedEngine);
                } catch (Throwable $e) {
                    $dbWarning = 'Result computed, but could not save to database: ' . $e->getMessage();
                }
            }
        }
    }
    }
}

$recentChecks = [];
try {
    $pdo = get_db_connection();
    $recentChecks = get_recent_checks($pdo, 15);
} catch (Throwable $e) {
    $dbWarning = $dbWarning !== '' ? $dbWarning : ('Database connection error: ' . $e->getMessage());
}
?>
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fake News Detector — Claim, Article &amp; Link Verifier</title>
    <link rel="stylesheet" href="style.css">
</head>
<body>
<div class="container">
    <header class="site-header">
        <div>
            <h1>Fake News &amp; Claim Verifier</h1>
            <p class="subtitle">Cross-reference news claims, articles, website URLs, and podcast transcripts or links against live search evidence, fact-checking sources, and logical analysis.</p>
        </div>
        <span class="mode-badge"><?= $geminiConfigured ? 'Gemini Search Grounding Ready' : 'Live Web Search + ML Ready' ?></span>
    </header>

    <main>
        <section class="card" aria-labelledby="verify-heading">
            <h2 id="verify-heading">Verify a News Claim, Article, URL, or Podcast</h2>
            <form method="post" action="index.php">
                <input type="hidden" name="csrf_token" value="<?= e($csrfToken) ?>">

                <div class="form-grid">
                    <div class="form-row">
                        <label for="engineInput">Verification Engine</label>
                        <select id="engineInput" name="engine">
                            <option value="auto" <?= $submittedEngine === 'auto' ? 'selected' : '' ?>>
                                Auto (<?= $geminiConfigured ? 'Gemini Search Grounding' : 'Live Web Search + Python ML' ?>)
                            </option>
                            <option value="gemini" <?= $submittedEngine === 'gemini' ? 'selected' : '' ?>>
                                Gemini API (Google Search Grounding)
                            </option>
                            <option value="live" <?= $submittedEngine === 'live' ? 'selected' : '' ?>>
                                Live Web Search + Fact-Check &amp; Python ML
                            </option>
                        </select>
                        <p class="help-text">
                            <?= $geminiConfigured
                                ? 'Gemini API key detected. Auto mode uses Gemini with Google Search Grounding.'
                                : 'No Gemini API key detected; Auto mode uses live news/fact-check search + local Python ML.' ?>
                        </p>
                    </div>

                    <div class="form-row">
                        <label for="inputType">Input Type</label>
                        <select id="inputType" name="input_type">
                            <option value="auto" <?= $submittedType === 'auto' ? 'selected' : '' ?>>Auto-Detect</option>
                            <option value="claim" <?= $submittedType === 'claim' ? 'selected' : '' ?>>News Claim / Statement</option>
                            <option value="article" <?= $submittedType === 'article' ? 'selected' : '' ?>>News Article Text</option>
                            <option value="url" <?= $submittedType === 'url' ? 'selected' : '' ?>>Website URL</option>
                            <option value="podcast" <?= $submittedType === 'podcast' ? 'selected' : '' ?>>Podcast Transcript / Link</option>
                        </select>
                    </div>
                </div>

                <div class="form-row">
                    <label for="contentInput">News Claim, Article Text, URL, or Podcast Transcript/Link</label>
                    <textarea
                        id="contentInput"
                        name="content"
                        rows="5"
                        placeholder="Paste a news claim, article text, website URL (https://...), or podcast transcript/link to verify..."
                        required
                    ><?= e($submittedInput) ?></textarea>
                    <p class="help-text">Only news claims, articles, URLs, podcast transcripts/links, and factual statements are evaluated.</p>
                </div>

                <div class="form-actions">
                    <button type="submit" class="btn-primary">Verify</button>
                    <a href="index.php" class="btn-secondary">Clear</a>
                </div>
            </form>
        </section>

        <?php if ($errorMessage !== ''): ?>
            <section class="card" aria-live="polite">
                <div class="notice-box error"><?= e($errorMessage) ?></div>
            </section>
        <?php endif; ?>

        <?php if ($result !== null): ?>
            <section class="card" aria-live="polite" aria-labelledby="result-heading">
                <h2 id="result-heading">Verification Result</h2>

                <?php if ($result['status'] === 'out_of_scope'): ?>
                    <div class="notice-box"><?= e((string)$result['explanation']) ?></div>
                <?php else:
                    $score = (int)$result['accuracy_score'];
                    $tone = score_tone_class($score);
                ?>
                    <div class="result-summary">
                        <div class="score-row">
                            <span class="score-value"><?= $score ?>%</span>
                            <span class="score-badge <?= e($tone) ?>"><?= e(score_label($score)) ?></span>
                            <span class="type-pill"><?= e((string)$result['input_type']) ?></span>
                        </div>
                        <p class="score-caption">
                            Accuracy Possibility &middot; <?= e(format_engine_label((string)($result['engine'] ?? ''))) ?>
                        </p>
                        <div class="progress-track" aria-hidden="true">
                            <div class="progress-fill <?= e($tone) ?>" style="width: <?= $score ?>%;"></div>
                        </div>
                    </div>

                    <div class="result-block">
                        <h3>Explanation</h3>
                        <p><?= e((string)$result['explanation']) ?></p>
                    </div>

                    <?php if (!empty($result['suggestions'])): ?>
                        <div class="result-block">
                            <h3>External Fact-Checks &amp; Credible Sources</h3>
                            <ul class="suggestions-list">
                                <?php foreach ($result['suggestions'] as $tip): ?>
                                    <li><?= render_suggestion_html((string)$tip) ?></li>
                                <?php endforeach; ?>
                            </ul>
                        </div>
                    <?php endif; ?>
                <?php endif; ?>
            </section>
        <?php endif; ?>

        <section class="card" aria-labelledby="history-heading">
            <h2 id="history-heading">Recent Verification History</h2>

            <?php if ($dbWarning !== ''): ?>
                <div class="notice-box error" style="margin-bottom: 12px;"><?= e($dbWarning) ?></div>
            <?php endif; ?>

            <?php if (empty($recentChecks)): ?>
                <p class="empty-text">No verification checks recorded yet.</p>
            <?php else: ?>
                <div class="table-wrap">
                    <table class="history-table">
                        <thead>
                            <tr>
                                <th>Date</th>
                                <th>Type</th>
                                <th>Claim / Input</th>
                                <th>Accuracy</th>
                                <th>Summary</th>
                                <th style="width: 110px;">Action</th>
                            </tr>
                        </thead>
                        <tbody>
                            <?php foreach ($recentChecks as $row):
                                $rowScore = (int)($row['score_percent'] ?? 0);
                                $rowTone = score_tone_class($rowScore);
                                $rowSummary = (string)($row['parsed_summary']['explanation'] ?? '');
                            ?>
                                <tr>
                                    <td class="col-date"><?= e((string)($row['created_at'] ?? '')) ?></td>
                                    <td><span class="type-pill"><?= e((string)($row['input_type'] ?? 'claim')) ?></span></td>
                                    <td class="col-input"><?= e(truncate_text((string)($row['input_value'] ?? ''), 100)) ?></td>
                                    <td><span class="score-pill <?= e($rowTone) ?>"><?= $rowScore ?>%</span></td>
                                    <td class="col-summary"><?= e(truncate_text($rowSummary, 150)) ?></td>
                                    <td class="col-action">
                                        <form method="post" action="index.php" style="display: inline;" onsubmit="return confirm('Delete this verification history entry?');">
                                            <input type="hidden" name="csrf_token" value="<?= e($csrfToken) ?>">
                                            <input type="hidden" name="action" value="delete">
                                            <input type="hidden" name="id" value="<?= (int)($row['id'] ?? 0) ?>">
                                            <button type="submit" class="btn-delete">Delete</button>
                                        </form>
                                    </td>
                                </tr>
                            <?php endforeach; ?>
                        </tbody>
                    </table>
                </div>
            <?php endif; ?>
        </section>
    </main>
</div>
</body>
</html>
