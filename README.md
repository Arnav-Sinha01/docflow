# DocFlow: receipts and invoices in, validated data out

[![CI](https://github.com/Arnav-Sinha01/docflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/docflow/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12-3776ab)
![Postgres](https://img.shields.io/badge/PostgreSQL-16-336791)
![MCP](https://img.shields.io/badge/MCP-server-black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

DocFlow is an intelligent-document-processing (IDP) service. It reads receipts and invoices (PDFs, scans and phone photos),
extracts structured data with OCR and a local LLM, and checks the arithmetic. Documents it can trust are **auto-approved**.
The rest go to a **human review queue** with the reason attached. Around the core it has the pieces a finance or
ops team would actually wire up:

- **REST API:** FastAPI, idempotent uploads, review actions with an audit trail, CSV export and spend reports.
- **Storage:** PostgreSQL (SQLite for local use), tested on both.
- **Agent access:** an **MCP server**, plus a **tool-calling agent** on a local model that answers "how much did we spend at X?" from SQL.
- **RPA:** a **Playwright bot** that logs into a supplier portal and harvests new invoices.
- **Automation:** an **n8n workflow** that alerts reviewers and posts a daily digest, using signed webhooks.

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

Evaluated on **[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)**: real Indonesian restaurant and shop
receipts with labelled totals, taxes, discounts, payments and line items. All rule and prompt work used the validation
split (100 receipts) and the train split (800). The **test split (100 receipts)** is reported below, twice: from the
dataset's own OCR text (extraction and validation alone), and from the **receipt photos** through RapidOCR (the full
pipeline).

| Input | Extractor | Totals correct | Field F1 | Item F1 | Auto-approved | Correct when auto-approved | LLM used | Extraction p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dataset text | Regex rules only | 82% | 0.875 | 0.779 | 67% | 97.0% | 0% | 0.1 ms / 0.2 ms |
| Dataset text | LLM only | 75% | 0.817 | 0.712 | 42% | 97.6% | 100% | 8.3 s / 17.6 s |
| Dataset text | **Cascade** (rules, LLM on failure) | **88%** | **0.894** | **0.813** | **77%** | **97.4%** | 33% | 0.2 ms / 12.9 s |
| Photo → RapidOCR | Regex rules only | 66% | 0.768 | 0.618 | 45% | 95.6% | 0% | 0.3 ms / 0.7 ms |
| Photo → RapidOCR | LLM only | 65% | 0.735 | 0.555 | 28% | 100% | 100% | 7.4 s / 18.0 s |
| Photo → RapidOCR | **Cascade** | **72%** | **0.791** | 0.595 | **54%** | **96.3%** | 55% | 5.2 s / 16.6 s |

- **The cascade is the shipped default.** It gets 6 more points of totals right than rules alone and auto-approves 10 more
  receipts per hundred at the same precision, while calling the model for only a third of documents. Two thirds of receipts cost about a millisecond.
- **Why not send everything to the LLM?** Alone, Qwen2.5-3B is less accurate than the rules (75% vs 82% of totals),
  about 65,000x slower (8.3 s vs 0.13 ms per receipt), and auto-approves far fewer receipts. A small local model is most useful as the fallback for
  receipts the rules cannot reconcile, and that is where the cascade's gains come from.
- **Validation keeps photos safe even when OCR is messy.** From photos, totals drop to 72%, but the receipts that skip
  review are still 96.3% correct: misread digits usually break the arithmetic, so those receipts land in the review queue.
- **"Auto-approved" is the number that matters to a finance team:** a receipt that skips human review was right
  97.4% of the time. Every other receipt waits in the review queue with the reason attached.
- Per-field scores, latency and every prediction are in [`evals/results/`](evals/results).

### How the test set was used (and why there are two runs)

The first test run, made with the rules as they stood after validation work, scored **76%** totals and only **87.1%**
correct among auto-approved receipts, against 89% and 98.6% on validation. The rules had been fitted to the layouts in
the validation split. While confirming the drop, I read four test receipts, then switched to the **train split** for
the error analysis so that the fixes would come from data the test set does not contain. The failure types were:

- item-count lines (`Total Item: 3`) read as the total;
- `SUB. TOTAL` not recognised as a subtotal;
- register abbreviations for the total (`TL`, `DUE`, `Amount:`, `Netto`);
- most importantly, **no check that the total covers the line items** when a receipt has no subtotal.

The new `items_exceed_total` rule now sends those receipts to the LLM or to review instead of approving them.
On train, totals went from 75.9% to 87.6% and auto-approved precision from 93.4% to 98.5%. The table above is the
second and final test run. Both runs are disclosed here because a test set that has been looked at is no longer fully
blind.


## How the pieces work

**Extraction cascade.** Most receipts are regular enough for keyword rules, which are free and take about 1 ms. Every
result is checked by deterministic business rules:

- the items sum to the subtotal;
- subtotal + tax + service − discount equals the total (tax-inclusive and tax-exclusive printing both accepted);
- cash − change equals the total;
- a total exists and is positive.

Only documents that fail go to the LLM (Qwen2.5-3B in Ollama). Its output is constrained to the `Receipt` JSON schema,
with every key required but nullable, because optional keys let a small model silently drop fields. It gets one worked
example and is retried with the validation error if its JSON doesn't parse. Whatever still fails reconciliation waits
for a person, with the reason attached.

**Amounts are parsed once, carefully.** The model copies amounts exactly as printed (`45.000`, `1,234.50`, `Rp 60.000`), and a
single audited parser turns them into `Decimal`s. That keeps the model from doing arithmetic, which small models get wrong.

**Human in the loop.** Reviewers can `approve`, `reject` or `correct`. A correction is schema-validated and re-checked by
the same rules: a fix that still doesn't add up stays in the queue. Every action is written to an append-only
`review_events` table, and re-uploading the same bytes returns the existing document (SHA-256 de-duplication).

**Agents.** `docflow/tools.py` defines the operations once: search, details, review queue, spend by merchant or month,
queue stats and approve. They are exposed three ways:

| Interface | Run | Notes |
|---|---|---|
| REST | `uvicorn docflow.api:app` | Optional `X-API-Key` auth |
| MCP server | `python -m docflow.mcp_server` | Read tools carry `readOnlyHint`; approve is the only write |
| Local agent | `python -m docflow.agent "How much did we spend at each merchant?"` | Ollama tool calling; read-only |

The agent has a code-level guardrail. While testing it on the real model, Qwen2.5-3B kept adding a "this year" date filter
that nobody asked for, which silently emptied the results. Date arguments are now dropped unless the question mentions
a time period, and the trace records the drop.

**RPA.** `rpa/bot.py` signs in to a supplier portal, walks every page of the invoice table, downloads new PDFs and
uploads them with `source=rpa`. It is idempotent: a state file plus DocFlow's own de-duplication. It retries flaky steps and
saves a screenshot on failure. `rpa/portal.py` is a mock portal (fictional suppliers) so the whole flow runs locally and in CI.

**n8n.** `n8n/docflow-review-alerts.json` is an importable workflow. It verifies DocFlow's HMAC-SHA256 webhook signature
(timing-safe), fetches flagged documents and alerts a Slack channel, and on weekday mornings posts a queue digest. Tests keep its
node graph valid and its API paths in sync with the server.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
ollama pull qwen2.5:3b                             # optional: the rules path works without a model
uvicorn docflow.api:app --host 127.0.0.1 --port 8000

curl -s -F "file=@receipt.jpg" http://127.0.0.1:8000/v1/documents
curl -s http://127.0.0.1:8000/v1/review-queue
curl -s -X POST http://127.0.0.1:8000/v1/documents/<id>/review -H 'content-type: application/json' \
     -d '{"action": "correct", "reviewer": "asha", "corrections": {"total": "68.200"}}'
```

Full stack (PostgreSQL, Ollama, API, n8n, and the demo portal):

```bash
docker compose up -d --build
docker compose exec ollama ollama pull qwen2.5:3b
docker compose --profile demo up -d portal
python -m rpa.bot --portal http://127.0.0.1:8100 --docflow http://127.0.0.1:8000
```

Configuration is all environment variables (`DOCFLOW_*`, see `.env.example`): database URL, model, extractor
(`rules` / `llm` / `cascade`), API key, webhook URL and secret, upload limit, arithmetic tolerance.

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | Upload (PDF, PNG, JPG, WEBP, TIFF, BMP). `201` new, `200` + `x-docflow-duplicate` if already seen |
| `GET /v1/documents?q=&status=&date_from=&date_to=` | Search |
| `GET /v1/documents/{id}` | Fields, validation issues, review history |
| `GET /v1/review-queue` | Waiting documents with reasons, oldest first |
| `POST /v1/documents/{id}/review` | `approve` · `reject` · `correct` (409 if already final) |
| `GET /v1/reports/spend?group_by=merchant\|month` | Approved spend |
| `GET /v1/stats` · `GET /v1/export.csv` | Queue counts and straight-through rate · accounting export |
| `POST /v1/ask` | Natural-language question → agent answer + tool trace |

## Evaluate it yourself

```bash
python -m evals.prepare_cord --split validation   # development split (prompt and rule work happened here)
python -m evals.prepare_cord --split train        # error analysis: labels only, fetched with HTTP range reads
python -m evals.prepare_cord                      # test split
python -m evals.run_eval --extractor cascade --ocr rapidocr
```

## Tests and CI

91 tests (89% coverage) cover:

- amount and date parsing, extraction rules and validation;
- the LLM client against a mock server (schema, retries, outage);
- the cascade, OCR of PDFs and real images;
- the full API workflow (review, corrections, idempotency, reports, CSV, API key, signed webhooks);
- the agent loop and its guardrail;
- the MCP server through the protocol path;
- the n8n graph and the eval metrics;
- an **end-to-end RPA run in a real headless browser**.

CI runs them on Python 3.10 and 3.12 against SQLite **and PostgreSQL 16**. It then builds the Docker image and pushes a
photo-only receipt through OCR in the container.

## Limitations

- OCR is the bigger error source on photos: the cascade gets 88% of totals from clean text but 72% from photos. RapidOCR
  merges neighbouring rows (`Total... Pay Cash 50.000 Change:9,000`) and glues tokens together (`PB110%`). A
  layout-aware OCR or a vision-language model reading the photo directly is the next thing to try.
- Evaluated on Indonesian restaurant receipts (CORD). Invoices with tables spanning pages, or handwriting, would need layout-aware models.
- The 3B model sometimes adds a currency symbol to answers; amounts themselves come from SQL, never from the model.
- Schema changes use `create_all`; a real deployment would add Alembic migrations.

## Data

CORD v2 (Park et al., 2019, *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*), CC-BY-4.0, is downloaded at
eval time and never committed. The per-receipt predictions in `evals/results/` are derived from CORD and shared under
the same licence. Sample receipts in tests and the portal are generated and fictional.

## Tech stack

Python · FastAPI · pydantic · SQLAlchemy 2 · PostgreSQL · PyMuPDF · RapidOCR (ONNX) · Ollama (Qwen2.5-3B) · MCP ·
Playwright · n8n · pytest · Ruff · Docker Compose · GitHub Actions
