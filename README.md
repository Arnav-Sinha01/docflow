# DocFlow

[![CI](https://github.com/Arnav-Sinha01/docflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/docflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

DocFlow reads receipts and invoices (PDFs, scans and phone photos), pulls out the merchant, date, line items, tax and
total, and checks that the numbers add up. If they do, the document is approved automatically. If they don't, it goes
to a review queue with the reason, and a person approves, rejects or corrects it.

Around the extraction there are the parts that usually come with it in a real setup: a FastAPI service on PostgreSQL,
an MCP server and a small tool-calling agent for asking questions about the data, a Playwright bot that downloads
invoices from a supplier portal, and an n8n workflow that alerts reviewers.

```mermaid
flowchart LR
    subgraph Ingest
      U[Upload API] --> D
      R[RPA bot<br/>Playwright] --> D
    end
    D[Document] --> O{Text layer?}
    O -->|PDF| T[PyMuPDF text]
    O -->|scan / photo| OC[RapidOCR<br/>+ row grouping]
    T --> X1[Regex rules]
    OC --> X1
    X1 --> V1{Arithmetic<br/>reconciles?}
    V1 -->|yes| A[auto_approved]
    V1 -->|no| X2[Local LLM<br/>schema-constrained JSON]
    X2 --> V2{Reconciles?}
    V2 -->|yes| A
    V2 -->|no| Q[needs_review<br/>queue]
    Q -->|approve / correct / reject| H[Reviewer<br/>audit trail]
    A & H --> DB[(PostgreSQL)]
    DB --> API[REST · CSV · reports]
    DB --> MCP[MCP server]
    DB --> AG[Tool-calling agent]
    Q -. signed webhook .-> N8N[n8n: alert + daily digest]
```

## Results

Measured on the test split of [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2): 100 real receipts from
Indonesian shops and restaurants, with labelled totals, taxes, discounts, payments and line items. All my rule and
prompt work used the validation split (100 receipts) and the train split (800). Each setup was run on the dataset's own
OCR text, which measures extraction on its own, and on the receipt photos through RapidOCR, which is the whole pipeline.

| Input | Extractor | Totals correct | Field F1 | Item F1 | Auto-approved | Correct when auto-approved | LLM used | Extraction p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dataset text | Regex rules only | 82% | 0.875 | 0.779 | 67% | 97.0% | 0% | 0.1 ms / 0.2 ms |
| Dataset text | LLM only | 75% | 0.817 | 0.712 | 42% | 97.6% | 100% | 8.3 s / 17.6 s |
| Dataset text | **Cascade** | **88%** | **0.894** | **0.813** | **77%** | **97.4%** | 33% | 0.2 ms / 12.9 s |
| Photo → RapidOCR | Regex rules only | 66% | 0.768 | 0.618 | 45% | 95.6% | 0% | 0.3 ms / 0.7 ms |
| Photo → RapidOCR | LLM only | 65% | 0.735 | 0.555 | 28% | 100% | 100% | 7.4 s / 18.0 s |
| Photo → RapidOCR | **Cascade** | **72%** | **0.791** | 0.595 | **54%** | **96.3%** | 55% | 5.2 s / 16.6 s |

"Cascade" means rules first, and the LLM only when the rules' result doesn't add up. It's the default. Compared with
rules alone it gets 6 more totals right per hundred receipts and auto-approves 10 more at about the same precision. The
model is called for a third of the receipts, so the other two thirds still take about a millisecond.

Running the LLM on everything is worse. On its own, Qwen2.5-3B gets 75% of totals against 82% for the rules, takes
8.3 s per receipt instead of 0.13 ms, and auto-approves far fewer. It works better as a fallback for the receipts the
rules can't reconcile.

Photos are harder: totals drop to 72%. The receipts that still get auto-approved are 96.3% correct, though, because a
misread digit usually breaks the arithmetic and the receipt goes to review instead.

The column I watch most is "correct when auto-approved", since those receipts never get looked at by a person.
Per-field scores, latencies and every prediction are in [`evals/results/`](evals/results).

### The test set was used twice

My first test run got 76% of totals right, and only 87.1% of the auto-approved receipts were correct. The same rules
had scored 89% and 98.6% on validation, so they were overfitted to the validation layouts. I read four test receipts
while confirming the drop, then moved the error analysis to the train split so the fixes wouldn't come from test data.
The main problems were:

- item-count lines like `Total Item: 3` were read as the total
- `SUB. TOTAL` wasn't recognised as a subtotal
- register abbreviations for the total (`TL`, `DUE`, `Amount:`, `Netto`) were missed
- nothing checked that the total covers the line items when a receipt has no subtotal (the important one)

I added an `items_exceed_total` check, which sends those receipts to the LLM or to review. On train, totals went from
75.9% to 87.6% and auto-approved precision from 93.4% to 98.5%. The table above is the second test run. I'm reporting
both because a test set you've already looked at isn't fully blind any more.

## How it works

### Extraction

Most receipts are regular enough for keyword rules, which take about a millisecond. Every result then goes through the
same checks:

- line items sum to the subtotal
- subtotal + tax + service − discount = total (receipts print tax both included and excluded; both are accepted)
- cash − change = total
- there is a total and it's positive

Only receipts that fail go to the LLM (Qwen2.5-3B through Ollama). Its output is constrained to the `Receipt` JSON
schema. Every key is required but nullable, because with optional keys the small model tended to just leave fields
out. The prompt has one worked example, and if the JSON doesn't validate the model gets one retry with the error.
Anything that still doesn't reconcile goes to the review queue.

The model copies amounts as they're printed (`45.000`, `1,234.50`, `Rp 60.000`) and a single parser converts them to
`Decimal`, so the model never does arithmetic. 3B models are bad at it.

### Review

Reviewers can approve, reject or correct. A correction is validated against the schema and re-checked with the same
rules, so a fix that still doesn't add up stays in the queue. Every action is written to an append-only
`review_events` table. Uploading the same file twice returns the existing document (SHA-256 of the bytes).

### Agent access

The operations (search, document details, review queue, spend by merchant or month, queue stats and approve) are
defined once in `docflow/tools.py` and exposed three ways:

| Interface | Run | Notes |
|---|---|---|
| REST | `uvicorn docflow.api:app` | Optional `X-API-Key` auth |
| MCP server | `python -m docflow.mcp_server` | Read tools carry `readOnlyHint`; approve is the only write |
| Local agent | `python -m docflow.agent "How much did we spend at each merchant?"` | Ollama tool calling, read-only |

When I tried the agent with the real model, Qwen2.5-3B kept adding a "this year" date filter nobody asked for, which
quietly returned nothing. Date arguments are now dropped unless the question mentions a time period, and the trace
shows when that happens.

### RPA bot

`rpa/bot.py` logs in to a supplier portal, goes through every page of the invoice table, downloads new PDFs and uploads
them with `source=rpa`. A state file plus DocFlow's duplicate check make re-runs safe. Flaky steps are retried and a
screenshot is saved on failure. `rpa/portal.py` is a mock portal with made-up suppliers, so the whole flow runs locally
and in CI.

### n8n

`n8n/docflow-review-alerts.json` can be imported into n8n. It checks DocFlow's HMAC-SHA256 webhook signature with a
timing-safe compare, fetches the flagged documents and posts to Slack, and sends a queue summary on weekday mornings. A
test keeps the node graph valid and checks that the API paths it calls exist.

## Running it

```bash
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
ollama pull qwen2.5:3b                             # optional, the rules work without a model
uvicorn docflow.api:app --host 127.0.0.1 --port 8000

curl -s -F "file=@receipt.jpg" http://127.0.0.1:8000/v1/documents
curl -s http://127.0.0.1:8000/v1/review-queue
curl -s -X POST http://127.0.0.1:8000/v1/documents/<id>/review -H 'content-type: application/json' \
     -d '{"action": "correct", "reviewer": "asha", "corrections": {"total": "68.200"}}'
```

With Docker (PostgreSQL, Ollama, the API, n8n and the demo portal):

```bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:3b
docker compose --profile demo up -d portal
python -m rpa.bot --portal http://127.0.0.1:8100 --docflow http://127.0.0.1:8000
```

Settings are environment variables (`DOCFLOW_*`, see `.env.example`): database URL, model, extractor
(`rules` / `llm` / `cascade`), API key, webhook URL and secret, upload limit and arithmetic tolerance.

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | Upload (PDF, PNG, JPG, WEBP, TIFF, BMP). `201` if new, `200` with `x-docflow-duplicate` if already seen |
| `GET /v1/documents?q=&status=&date_from=&date_to=` | Search |
| `GET /v1/documents/{id}` | Fields, validation issues, review history |
| `GET /v1/review-queue` | Documents waiting for review, oldest first |
| `POST /v1/documents/{id}/review` | `approve`, `reject` or `correct` (409 if already final) |
| `GET /v1/reports/spend?group_by=merchant\|month` | Approved spend |
| `GET /v1/stats`, `GET /v1/export.csv` | Queue counts and straight-through rate; CSV for accounting |
| `POST /v1/ask` | Question in plain English, answered by the agent, with its tool calls |

## Running the eval

```bash
python -m evals.prepare_cord --split validation   # development split
python -m evals.prepare_cord --split train        # labels only, fetched with HTTP range reads
python -m evals.prepare_cord                      # test split
python -m evals.run_eval --extractor cascade --ocr rapidocr
```

Runs save a checkpoint after every receipt, so an interrupted run picks up where it stopped (`--fresh` starts over).

## Tests

91 tests, 89% coverage. They cover parsing, the rules and validation, the LLM client against a mock server (schema,
retries, outage), OCR on PDFs and real images, the API workflow (review, corrections, duplicates, reports, CSV, API
key, signed webhooks), the agent and its guardrail, the MCP server, the n8n graph, the eval metrics, and an end-to-end
RPA run in a headless browser.

CI runs them on Python 3.10 and 3.12 against both SQLite and PostgreSQL 16, then builds the Docker image and runs a
photo-only receipt through OCR inside the container.

## Known limitations

- Most errors on photos come from OCR: 88% of totals from clean text vs 72% from photos. RapidOCR merges neighbouring
  rows (`Total... Pay Cash 50.000 Change:9,000`) and glues tokens together (`PB110%`). A layout-aware OCR, or a
  vision-language model reading the photo directly, is what I'd try next.
- It has only been tested on Indonesian restaurant and shop receipts. Invoices with tables across pages, or
  handwriting, would need layout-aware models.
- The 3B model sometimes adds a currency symbol to agent answers. The amounts themselves come from SQL, not the model.
- Tables are created with `create_all`. A real deployment would need Alembic migrations.

## Data

CORD v2 (Park et al., 2019, *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*) is CC BY 4.0. It's
downloaded when you run the eval and isn't committed. The per-receipt predictions in `evals/results/` are derived from
it and shared under the same licence. The sample receipts in the tests and the mock portal are generated.

## Stack

Python, FastAPI, pydantic, SQLAlchemy 2, PostgreSQL, PyMuPDF, RapidOCR (ONNX), Ollama (Qwen2.5-3B), MCP, Playwright,
n8n, pytest, Ruff, Docker Compose, GitHub Actions
