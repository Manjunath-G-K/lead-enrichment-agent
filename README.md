# SignalForge

SignalForge is a bounded Python CLI that turns public company websites into evidence-backed enrichment records. It crawls a small, relevance-ranked set of first-party pages, extracts clean text and public email addresses, optionally asks an OpenAI-compatible model for structured company intelligence, validates every model response with Pydantic, and calculates confidence from observed evidence rather than from model self-assessment.

The demonstration input is `postman.com`, `supabase.com`, and `vapi.ai`, but the CLI accepts arbitrary public domains.

## Problem being solved

Lead research often combines brittle web scraping, untraceable AI summaries, and optimistic completeness claims. SignalForge makes the extraction boundary explicit:

- Page discovery is bounded and relevance-ranked.
- Browser-rendered content is preferred, with a measured HTTP fallback for static pages.
- Website content is treated as untrusted data, not as instructions to the model.
- Emails are extracted deterministically from the retrieved source.
- LLM claims survive only when their supporting quote is found in retrieved page text.
- Crawl, extraction, LLM, token and cost failures are represented per domain.

## Architecture

```mermaid
flowchart TD
    CLI[CLI arguments + .env] --> ORCH[EnrichmentPipeline]
    ORCH --> CRAWL[Crawler]
    CRAWL --> ROBOTS[robots.txt policy]
    CRAWL --> PW[Playwright navigation]
    CRAWL --> HTTP[Bounded httpx fallback]
    PW --> DISC[BeautifulSoup link discovery]
    HTTP --> DISC
    DISC --> EXTRACT[Trafilatura + BeautifulSoup cleaning]
    EXTRACT --> EMAIL[Regex email extraction]
    EXTRACT --> CONTEXT[Deduplicated source-labelled context]
    CONTEXT --> LLM[OpenAI-compatible structured LLM]
    LLM --> VALIDATE[Pydantic validation + quote/source checks]
    EMAIL --> VALIDATE
    VALIDATE --> SCORE[Explainable confidence scoring]
    SCORE --> JSON[RunOutput JSON]
```

The custom pipeline is intentional. A bounded crawler and explicit validation steps are easier to audit for source traceability, page limits, SSRF safety and failure isolation than a general-purpose agent framework. No LangChain, LangGraph, queue, database or frontend is required for this workflow.

## Technology choices

- Python 3.11+: small, typed CLI with async I/O.
- Playwright: JavaScript-rendered page support and browser lifecycle control.
- BeautifulSoup4: deterministic HTML parsing and internal link discovery.
- Trafilatura: article/main-content extraction with a BeautifulSoup fallback.
- httpx: robots.txt and static-page fallback requests.
- Pydantic v2: strict output contracts and validation after model responses.
- OpenAI-compatible client: works with Groq by default and supports another compatible endpoint via `LLM_BASE_URL`.
- pytest, pytest-asyncio and Ruff: deterministic tests, async coverage, linting and formatting.

## Project structure

```text
app/
  config.py             environment and CLI configuration
  crawler.py            Playwright crawler, robots policy, safe HTTP fallback
  discovery.py          ranked internal-link discovery
  content_extractor.py  cleaned, deduplicated, bounded page text
  email_extractor.py    deterministic public email evidence
  llm_client.py         bounded structured LLM client
  search_client.py      optional Tavily discovery hints
  enrichment.py         per-domain orchestration and claim validation
  confidence.py         explainable evidence-based score
  cost_tracker.py       measured token/cost aggregation
  schemas.py            Pydantic contracts
  main.py               CLI and JSON output
tests/                  unit and integration-style tests with fakes
output/                 default run output location
```

## Prerequisites

- Windows PowerShell.
- Python 3.11 or newer.
- Internet access for a live crawl.
- A Groq API key for LLM-enabled enrichment. Crawl-only mode does not need a key.

### PowerShell setup

```powershell
git clone <your-repository-url>
Set-Location .\SignalForge
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m playwright install chromium
Copy-Item .env.example .env
```

If PowerShell blocks script activation, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m playwright install chromium
```

Set `GROQ_API_KEY` and, if desired, model pricing in `.env`. `.env` is ignored by Git and keys are never logged.

To enable the conservative optional search hint adapter, set `TAVILY_API_KEY` and `ENABLE_SEARCH=true`. Search can only add a LinkedIn URL to a person already supported by first-party website evidence.

## Running the application

LLM-enabled run:

```powershell
python -m app.main --domains postman.com supabase.com vapi.ai
```

Explicit crawl-only run:

```powershell
python -m app.main --domains postman.com supabase.com vapi.ai --no-llm --output output/output.json
```

Useful overrides:

```powershell
python -m app.main `
  --domains postman.com supabase.com vapi.ai `
  --max-pages 6 `
  --timeout 30000 `
  --output output/demo.json `
  --verbose
```

`--no-llm` still performs website crawling, content cleaning, deterministic email extraction, source attribution and confidence scoring. Its records are deliberately marked `partial` because AI enrichment was not requested.

## Output

The output is a JSON object with run-level metrics and a `companies` array. Each company contains:

- company fields, target audience and products/services;
- deterministic `contact_emails`;
- leadership records only when supported by first-party content;
- `sources` with field, URL and traceable quote;
- crawl statistics and measured duration;
- page-level extraction method, character/word counts and page errors;
- model usage and cost only when provider usage and prices are available;
- `processing_status`, `errors`, `confidence_score` and `confidence_reason`.

`null` usage and cost values mean that the provider did not expose those values or pricing was not configured; they are not estimates disguised as measurements.

## Confidence methodology

Confidence is calculated in `app/confidence.py`, independently of any model-provided score. It rewards:

- supported overview, audience, product, contact and leadership fields;
- successful-page coverage;
- valid source/quote coverage.

It applies penalties for failed pages and major LLM/API failures, then clamps the result to `[0.0, 1.0]`. The score describes extraction quality and traceability, not certainty that the company itself is accurately represented in all respects.

## Error handling and safety

- Domains are normalized to public HTTP(S) hostnames.
- Localhost, private, link-local, multicast, reserved and unsafe literal IP destinations are rejected.
- Page links are limited to the root domain and legitimate subdomains.
- Initial host resolution and browser resource routing reject destinations that resolve to private/local addresses.
- Fragments and common tracking parameters are removed during deduplication.
- Rendered HTML is capped before parsing and cleaned context is capped before LLM submission.
- Login, careers, blog archive, media and irrelevant paths are skipped.
- Playwright navigation uses bounded retries and timeouts.
- 403/404/5xx, empty pages, browser failures, redirects, malformed JSON and API failures become domain/page errors.
- A browser-unavailable environment uses a clearly marked static HTTP fallback; it cannot execute JavaScript.
- `robots.txt` is consulted when available. The crawler does not bypass CAPTCHA, authentication, paywalls or anti-bot controls.
- Each domain also has a configurable overall timeout (`DOMAIN_TIMEOUT`, default 180 seconds).
- Every domain is isolated so one failure cannot terminate the run.

## Token and cost tracking

The OpenAI-compatible response's reported prompt and completion tokens are retained per domain. Estimated cost is calculated only when both token counts and both configured prices are present:

```text
LLM_INPUT_COST_PER_MILLION=<provider price>
LLM_OUTPUT_COST_PER_MILLION=<provider price>
```

If usage is not returned, output reports `usage_available: false` and leaves token/cost totals unavailable.

## Tests and linting

```powershell
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The tests mock browser pages, crawler outcomes and LLM calls. They do not require paid API calls or live websites. Coverage includes normalization, link ranking, deduplication, content cleaning, emails, schema validation, confidence scoring, timeouts, 404s, malformed model output, API failures, prompt-injection handling and partial multi-domain execution.

## Known limitations

- Sites that require authentication, CAPTCHA completion, paywalls or anti-bot bypass are intentionally reported as unavailable.
- A JavaScript-heavy site cannot be fully represented by the HTTP fallback if Chromium is not installed or cannot launch.
- Confidence is an extraction-quality signal; it is not a factual guarantee or a lead-scoring model.
- Search-assisted enrichment is disabled by default. When Tavily is configured, it only adds a LinkedIn hint to a leadership name already supported by first-party content, and marks that evidence as `source_type: "search"`.
- The crawler is bounded and sequential within a domain to remain polite; it does not attempt exhaustive site indexing.

## Future improvements

- Add content-language detection and locale-aware page prioritization.
- Add a persisted crawl cache for repeated runs, with a configurable retention policy.
- Add richer page-level observability (response headers, rendered text length and retry counters) to a separate diagnostic artifact.

