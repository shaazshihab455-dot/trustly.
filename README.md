# Fake News Detector (PHP + MySQL + Python / Gemini API)

A clean, accessible Fake News Detection web application designed for local XAMPP environments (`C:\xampp\htdocs\fake news\`), connecting to MySQL on `127.0.0.1:3307` (`fake-news` database, `checks` table).

## Features

- **Multiple Input Types**: Supports news claims, full articles, website URLs, and podcast transcripts or podcast links (with automatic type detection).
- **Live Internet Cross-Referencing & AI Verification**:
  - **Gemini API (Google Search Grounding)** (`verify_gemini.py`): Uses Gemini REST API with live Google Search grounding when `GEMINI_API_KEY` is configured.
  - **Live Web Search + Fact-Check & Python ML** (`verify.py`): Cross-references Google News RSS, fact-checking sources (Snopes, PolitiFact, FactCheck.org, Reuters Fact Check), Wikipedia, and GDELT alongside a local `scikit-learn` (`TfidfVectorizer` + `LogisticRegression`) model and logical credibility heuristics.
  - **Auto Mode (Default)**: Automatically uses Gemini Search Grounding if `GEMINI_API_KEY` is present, and seamlessly uses Live Web Search + Python ML otherwise.
- **Strict Scope Guardrails**: Evaluates only news claims, articles, URLs, podcast transcripts/links, and factual statements. Trivial or unrelated queries (such as date, weather, greetings, or general chat) return:
  > *This feature is not available here. Please enter a news claim, article, or link to verify.*
- **Verification History**: Stores results in the `checks` table in the `fake-news` MySQL database (`127.0.0.1:3307`).

## Setup Guide

### 1. XAMPP & MySQL (Port 3307)

1. Start **Apache** and **MySQL** in the XAMPP Control Panel (MySQL on port `3307`).
2. Ensure database `fake-news` and table `checks` exist:

```sql
CREATE DATABASE IF NOT EXISTS `fake-news` CHARACTER SET utf8mb4 COLLATE utf8mb4_general_ci;
USE `fake-news`;

CREATE TABLE IF NOT EXISTS `checks` (
  `id` int(11) NOT NULL AUTO_INCREMENT,
  `input_type` varchar(20) NOT NULL,
  `input_value` text NOT NULL,
  `score_percent` int(11) NOT NULL,
  `summary` text DEFAULT NULL,
  `created_at` timestamp NULL DEFAULT current_timestamp(),
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci;
```

### 2. Python Dependencies

```bash
pip install scikit-learn joblib requests beautifulsoup4
```

### 3. Gemini API Key (Optional, for Search Grounding)

Create a `.env` file in `C:\xampp\htdocs\fake news\.env` (already blocked by `.htaccess` and `.gitignore`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Or configure `SetEnv GEMINI_API_KEY "..."` in Apache `httpd.conf` or as a Windows system environment variable.

### 4. Local ML Model (Already Included)

To retrain `model.pkl` and `vectorizer.pkl`:

```bash
python train_model.py
```

### 5. Open in Browser

Visit:

```text
http://localhost/fake%20news/index.php
```
