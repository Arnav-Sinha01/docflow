# DocFlow

[![CI](https://github.com/Arnav-Sinha01/docflow/actions/workflows/ci.yml/badge.svg)](https://github.com/Arnav-Sinha01/docflow/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

DocFlow reads receipts and invoices (PDFs, scans and phone photos), pulls out the merchant, date, line items, tax and
total, and checks that the numbers add up. If they do, the document is approved automatically. If they don't, it goes
to a review queue with the reason, and a person approves, rejects or corrects it.

Around the extraction there are the parts that usually come with it in a real setup: a FastAPI service on PostgreSQL,
a review screen, an MCP server and a small tool-calling agent for asking questions about the data, a Playwright bot
that downloads invoices from a supplier portal, and an n8n workflow that alerts reviewers.

[Try the review screen](https://arnav-sinha01.github.io/docflow/). It replays a session I recorded from the running
service on 13 receipt photos, so no server is involved, and you can approve or reject the two receipts I left in the queue.

![Reviewing a flagged receipt: the failed check, the approval with a note, and the audit trail](docs/demo.gif)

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
Indonesian shops and restaurants, with labelled totals, taxes, discounts, payments and line items. All rule, prompt and
training work used the validation split (100 receipts) and the train split (800). Each setup was run on the dataset's
own OCR text, which measures extraction on its own, and on the receipt photos through RapidOCR, which is the whole
pipeline. Five test receipts have no labelled total, so 95% is the most any setup can score on totals.

| Input | Extractor | Totals correct | Field F1 | Item F1 | Auto-approved | Auto-approved with a wrong total | Extraction p50 / p95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Dataset text | Regex rules only | 82% | 0.875 | 0.779 | 67% | 1, plus 1 with no label | under 1 ms |
| Dataset text | Qwen2.5-3B only | 80% | 0.838 | 0.689 | 45% | 0 | 9.7 s / 19.4 s |
| Dataset text | Cascade: rules, then the 3B (default) | 90% | 0.904 | 0.798 | 78% | 1, plus 1 with no label | 1 ms / 17.2 s |
| Dataset text | Fine-tuned Qwen2.5-0.5B only | 95% | 0.963 | 0.920 | 82% | 0, plus 3 with no label | 0.8 s / 1.8 s |
| Dataset text | Cascade: rules, fine-tuned 0.5B, then the 3B | 92% | 0.930 | 0.846 | 90% | 1, plus 2 with no label | 1 ms / 11.4 s |
| Photo → RapidOCR | Regex rules only | 66% | 0.768 | 0.618 | 45% | 1, plus 1 with no label | under 1 ms |
| Photo → RapidOCR | Qwen2.5-3B only | 67% | 0.759 | 0.568 | 31% | 0 | 8.2 s / 20.2 s |
| Photo → RapidOCR | Cascade: rules, then the 3B (default) | 74% | 0.808 | 0.590 | 55% | 1, plus 1 with no label | 5.5 s / 20.7 s |
| Photo → RapidOCR | Fine-tuned Qwen2.5-0.5B only | 85% | 0.898 | 0.787 | 67% | 1, plus 1 with no label | 0.7 s / 1.9 s |
| Photo → RapidOCR | Cascade: rules, fine-tuned 0.5B, then the 3B | 82% | 0.847 | 0.655 | 72% | 2, plus 1 with no label | 0.6 s / 18.6 s* |

\* Another program was using the GPU for the end of this run, so treat that latency as an upper bound. Accuracy is not
affected. Latency is extraction only, without OCR, on an RTX 3050 laptop GPU through Ollama.

The cascade runs the rules first and calls a model only when their result doesn't add up. With the 3B as the fallback
it is the default, and it gets 8 more totals right on photos than the rules alone. The 3B on its own is no better than the
rules (80% against 82% of totals on dataset text, 67% against 66% on photos) and thousands of times slower, so it
earns its place only as a fallback.

The fine-tuned 0.5B ([finetune/](finetune)) is the biggest change. It was trained with LoRA on 691 of the 800 train
receipts (the other 109 are near-copies of validation or test receipts), on the dataset text and on RapidOCR's
reading of the photos, and it is served through the same Ollama path at 0.8 GB of
GPU memory. With the same short prompt and output schema it beats the 3B by 24 points of totals on photos (95% interval
+15 to +33) and the untrained 0.5B by 46 (+36 to +56), in under a second. On photos it is also ahead of the default
cascade by 11 points of totals (+4 to +18) while auto-approving more, and on the 69 test receipts with no near-copy in
the training data the gain is the same (+12, from +3 to +22).

Adding it to the cascade, between the rules and the 3B, gets 8 more totals right on photos than the default (+2 to +14)
and auto-approves 17 more (+10 to +25). It also auto-approved one more receipt with a wrong labelled total on photos, and on dataset text one more
receipt with no labelled total, which can't be judged and so counts as wrong.
Before running the test I had decided that the default would only change if that count did not go up, so the default
is still rules then the 3B, and `cascade-ft` is a setting. The fine-tuned model alone did better still on photos, but
it wasn't the configuration the rule was written for, and I'm not switching to it after seeing the test.

A model's total is only auto-approved if that number is printed somewhere in the document text. The fine-tuned model
sometimes repairs an amount OCR misread, which is often right, but the arithmetic check can't tell a good repair from a
bad one, so those receipts go to review. This rule applies to every row in the table.

The column I watch most is the wrong totals among auto-approved receipts, since nobody looks at those. A receipt with
no labelled total can't be judged, so those are counted separately. Per-field scores, latencies and every prediction
are in [`evals/results/`](evals/results).

### Earlier test runs

My first test run got 76% of totals right, and only 87.1% of the auto-approved receipts were correct. The same rules
had scored 89% and 98.6% on validation, so they were overfitted to the validation layouts. I read four test receipts
while confirming the drop, then moved the error analysis to the train split so the fixes wouldn't come from test data.
The main problems were:

- item-count lines like `Total Item: 3` were read as the total
- `SUB. TOTAL` wasn't recognised as a subtotal
- register abbreviations for the total (`TL`, `DUE`, `Amount:`, `Netto`) were missed
- nothing checked that the total covers the line items when a receipt has no subtotal (the important one)

I added an `items_exceed_total` check, which sends those receipts to the LLM or to review. On train, totals went from
75.9% to 87.6% and auto-approved precision from 93.4% to 98.5%. The second test run gave 88% (dataset text) and 72% (photos) for the cascade. I'm reporting
both because a test set you've already looked at isn't fully blind any more.

The table above is a third run. Two settings changed on validation before it: Ollama's default repeat penalty is now
off for every model (it was working against copying numbers, since a total often repeats a subtotal), and the
printed-total rule was added. The rules, 3B and cascade rows were rerun with both. Against the second run that moved
the default cascade by +2 totals on each input (dataset text 0 to +5, photos -2 to +6), but item F1 on dataset
text fell from 0.813 to 0.798 (-0.031 to -0.001). The fine-tuned rows are their
first and only test run, after the model, prompt and decoding were frozen on validation. How that model was chosen,
and what didn't work, is in [finetune/README.md](finetune/README.md).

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

The service serves a review screen at `/` (plain JavaScript, no build step). It lists the queue with the reason each
document was flagged, shows the original next to the extracted fields, marks every amount it used in the OCR text, and
sends approve, correct and reject to the same API. To show originals, set `DOCFLOW_STORAGE_DIR`: each upload is then
kept under its SHA-256, never under the name the client sent, and served back with a `sandbox` content security policy.

The [public page](https://arnav-sinha01.github.io/docflow/) is that screen pointed at a recorded session.
`scripts/record_replay.py` uploads CORD test photos to a running service, records the reviews, and writes
`docs/replay/session.json` from the API's own answers. A test fails if the copy in `docs/` drifts from `docflow/web/`.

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
uvicorn docflow.api:app --host 127.0.0.1 --port 8000   # review screen at http://127.0.0.1:8000/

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
(`rules`, `llm`, `cascade`, `ft` or `cascade-ft`), the fine-tuned model's Ollama name (`DOCFLOW_FT_MODEL`), API key,
webhook URL and secret, where to keep originals (`DOCFLOW_STORAGE_DIR`), upload limit and arithmetic tolerance.

| Endpoint | Purpose |
|---|---|
| `POST /v1/documents` | Upload (PDF, PNG, JPG, WEBP, TIFF, BMP). `201` if new, `200` with `x-docflow-duplicate` if already seen |
| `GET /v1/documents?q=&status=&date_from=&date_to=` | Search |
| `GET /v1/documents/{id}` | Fields, validation issues, review history, the OCR text |
| `GET /v1/documents/{id}/file` | The original upload, when `DOCFLOW_STORAGE_DIR` is set |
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

111 tests, 95% coverage. They cover parsing, the rules and validation, the LLM client and the fine-tuned client against
a mock server (schema, retries, outage, the schema-on-retry path), a 20-receipt replay that fails CI if accuracy drops, OCR on PDFs and real images, the API workflow (review, corrections, duplicates, reports, CSV, API
key, signed webhooks), the review screen and stored originals, the agent and its guardrail, the MCP server, the n8n graph, the eval metrics, and an end-to-end
RPA run in a headless browser.

CI runs them on Python 3.10 and 3.12 against both SQLite and PostgreSQL 16, then builds the Docker image and runs a
photo-only receipt through OCR inside the container.

## Known limitations

- Most errors on photos come from OCR: the default cascade gets 90% of totals from clean text and 74% from photos,
  and the fine-tuned model 95% and 85%. RapidOCR merges neighbouring
  rows (`Total... Pay Cash 50.000 Change:9,000`) and glues tokens together (`PB110%`). A layout-aware OCR, or a
  vision-language model reading the photo directly, is what I'd try next.
- It has only been tested on Indonesian restaurant and shop receipts. Invoices with tables across pages, or
  handwriting, would need layout-aware models.
- The 3B model sometimes adds a currency symbol to agent answers. The amounts themselves come from SQL, not the model.
- Tables are created with `create_all`. A real deployment would need Alembic migrations.

## Data

CORD v2 (Park et al., 2019, *CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*) is CC BY 4.0. It's
downloaded when you run the eval. The only part committed is `tests/fixtures/cord_dev20.json`: the text and labels of
20 validation receipts, which the CI eval gate scores on every push, and the 13 test photos the public review page
replays (`docs/replay/`, resized). Those files and the per-receipt predictions in `evals/results/` are derived from
CORD and shared under the same licence. The sample receipts in the tests and the mock portal are generated.

## Stack

Python, FastAPI, pydantic, SQLAlchemy 2, PostgreSQL, PyMuPDF, RapidOCR (ONNX), Ollama (Qwen2.5-3B), MCP, Playwright,
n8n, pytest, Ruff, Docker Compose, GitHub Actions
