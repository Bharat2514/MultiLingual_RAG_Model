# PolyDoc — Multilingual RAG Assistant

Ask questions in **Hindi, English, or Hinglish** about **Hindi/English PDFs and
DOCX files** — including scanned documents — and get accurate, **source-cited**
answers in the language and register you asked in.

The hard parts, and what this repo actually solves:

| Challenge | Approach |
|---|---|
| **Cross-lingual retrieval** — a Hindi question must find the right English passage | `bge-m3` dense embeddings + learned sparse, fused with RRF, then cross-encoder reranked |
| **Scanned Hindi PDFs** — no text layer means empty context | Per-page text-density routing into Tesseract (`hin`+`eng`) with deskew/denoise preprocessing |
| **Hinglish** — romanized, code-mixed queries are out-of-distribution | Script detection → Devanagari transliteration → dual-query embedding, union before rerank |
| **Trust** — an unsourced answer can't be acted on | Inline citations to filename + page + snippet, and an enforced "not found in your documents" path |
| **A right citation with a wrong number** | Every answer sentence is checked against *its* cited passage; numbers must match exactly (`५०००` = `5,000`) |
| **Documents that talk to the model** — planted "ignore previous instructions" | Ingestion scans text *and* white/microscopic PDF text in English, Hindi, Hinglish; flagged passages are withheld from the model |
| **Answers are not actions** — readers need deadlines, eligibility, amounts | Document intelligence: deadline calendar, scheme eligibility evaluated as code, formula calculator, version diff, conflict detection |

Quality is measured, not asserted: see [Evaluation](#evaluation).

---

## Architecture

```
                ┌──────────────── INGESTION (async, Celery) ────────────────┐
 Upload  →  Validate  →  Text layer?  ──yes──►  Parse (PyMuPDF / python-docx)
 (PDF/DOCX)                   │ no                        │
                              ▼                           ▼
                    OCR (hin+eng, deskew)  ──►  Clean & normalize (NFC, de-hyphenate)
                                                          │
                                          Language detect → sentence-aware chunking
                                                          │
                                        bge-m3 dense + sparse → Qdrant upsert
                └───────────────────────────────────────────────────────────┘

                ┌──────────────────── QUERY (sync, streamed) ───────────────┐
 Query (hi/en/hinglish) → script detect → Hinglish normalize → embed →
   hybrid top-K (dense + sparse, RRF) → cross-encoder rerank → top-N →
   grounded prompt → LLM (streaming) → answer + citations → UI
                └───────────────────────────────────────────────────────────┘
```

| Layer | Choice |
|---|---|
| Backend | FastAPI (Python 3.11+), async SQLAlchemy 2 |
| Auth | Email + password accounts (argon2id), JWT in an httpOnly cookie |
| Ingestion worker | Celery + Redis |
| Parsing / OCR | PyMuPDF, python-docx, Tesseract (`hin`, `eng`), OpenCV |
| Embeddings | `BAAI/bge-m3` — dense + learned sparse from one pass, run directly on `transformers` |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder |
| Vector DB | Qdrant (named vectors: `dense` + `sparse`, payload-filtered) |
| LLM | **Gemini** (`gemini-3-flash-preview`), Claude, OpenAI (`gpt-4.1-mini`) or a local Ollama model — one swappable provider interface (PRD §8.3) |
| Metadata | PostgreSQL 16 |
| Frontend | Next.js 16 (App Router) + Tailwind v4, hand-rolled shadcn-style primitives |
| Eval | RAGAS + custom retrieval metrics |
| Observability | structlog, Prometheus |

Every model, store, and provider sits behind an interface and is config-driven
(NFR-9) — swap `EMBEDDING__MODEL_NAME` or `LLM__PROVIDER` without touching code.

---

## Quick start

**Prerequisites:** Docker, Python 3.11+, Node 20+, and one LLM key —
a [Gemini key](https://aistudio.google.com/apikey) (default), an Anthropic key, or an
OpenAI key.

```bash
git clone <repo> && cd multilingual-rag

make setup-mac      # macOS only: Tesseract + Hindi traineddata + fonts
make setup          # venv, Python deps, .env from template
$EDITOR .env        # set GOOGLE_API_KEY  (or ANTHROPIC_API_KEY + LLM__PROVIDER=anthropic,
                    #  or OPENAI_API_KEY + LLM__PROVIDER=openai)

make check-llm         # verifies the key and probes Hindi + Hinglish output
make install-ml        # torch + transformers (the retrieval models)
make download-models   # pre-fetch bge-m3 + reranker (~4.6 GB) into ./data/models
make infra             # Postgres + Redis + Qdrant in Docker
make dev               # API on http://localhost:8000  (docs at /docs)
make worker            # ingestion worker (separate terminal)

make web-install       # frontend dependencies
make web               # UI on http://localhost:3000
```

Open the UI and **sign up** — every document and question belongs to an
account, so the app sends you to `/login` until you have one.

Embeddings and reranking are **local** `bge-m3` models — the LLM key is used
only for answer generation, so the provider choice does not affect retrieval
quality or cost.

Recommended layout on Apple silicon: infrastructure in Docker, API and worker on
the **host**, so the embedding and reranker models get Metal (MPS) acceleration.
Containers fall back to CPU torch.

Fully containerised (reproducible, slower on Mac):

```bash
make up             # everything, including the frontend
```

Verify:

```bash
make health         # readiness probe across Postgres, Redis, Qdrant, LLM
make test           # unit tests
make lint           # ruff + mypy
```

---

## Make targets

| Target | Purpose |
|---|---|
| `make setup` | venv + dependencies + `.env` |
| `make setup-mac` | macOS system deps (Tesseract with Hindi) |
| `make install-ml` | torch + transformers (embedding/reranker stack) |
| `make download-models` | pre-fetch bge-m3 + reranker into `./data/models` |
| `make probe-crosslingual` | verify Hindi↔English retrieval with the real models |
| `make infra` / `make up` / `make down` | infra only / full stack / stop |
| `make dev` / `make worker` | run API / ingestion worker on the host |
| `make test` / `make test-all` / `make cov` | unit / full / coverage |
| `make lint` / `make fmt` | check / auto-fix |
| `make web` / `make web-install` | run / install the frontend |
| `make web-build` / `make web-lint` | production build / lint + typecheck |
| `make check-llm` | verify the LLM key (Gemini, Anthropic or OpenAI), list reachable models, probe Hindi + Hinglish |
| `make eval-full` / `make eval-full-resume` | full evaluation run / continue an interrupted one from its checkpoints |
| `make health` | pretty-printed readiness probe |
| `make clean` | stop containers **and delete all volumes** |

---

## Configuration

All settings are environment-driven with typed defaults
([`backend/app/core/config.py`](backend/app/core/config.py)). Nested groups use a
double-underscore delimiter:

```bash
EMBEDDING__DEVICE=mps        # auto | mps | cuda | cpu
RETRIEVAL__TOP_K=20          # hybrid candidates before rerank
RETRIEVAL__TOP_N=5           # chunks passed to the LLM
OCR__MIN_CHARS_PER_PAGE=50   # below this, a page is routed to OCR
LLM__PROVIDER=gemini         # gemini | anthropic | openai | ollama | mock
LLM__MODEL=                  # blank = provider default
```

Switching LLM vendor is a two-line change — set `LLM__PROVIDER` and the matching
key (`GOOGLE_API_KEY`, `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`). Nothing else in
the pipeline moves.

### Accounts

```bash
APP__SESSION_SECRET=...            # signs login tokens — set a random value
AUTH__TOKEN_TTL_HOURS=24           # how long a login lasts
AUTH__MAX_FAILED_LOGINS=10         # per email+IP, per 15 minutes, then 429
AUTH__COOKIE_SECURE=               # blank = on in production (HTTPS only)
AUTH__COOKIE_DOMAIN=               # only if UI and API are on different subdomains
```

In production the API **refuses to start** unless `APP__SESSION_SECRET` is a
random value of at least 32 characters — with the public default, anyone could
sign a login token for any user. Generate one with
`python -c 'import secrets; print(secrets.token_urlsafe(48))'`.

### Gemini quota note

A model appearing in `models.list()` does **not** mean your key can call it. Free
tier grants `limit: 0` on the Pro models, and `gemini-2.5-flash` returns 404
("no longer available to new users") on recently-created projects. `make
check-llm` probes each candidate for real and reports the first with usable
quota, so you get a concrete `LLM__MODEL=` value instead of a runtime 429.

Free tier is fine for development. The **evaluation harness (§12) issues
thousands of calls** across 150+ gold questions × ablation arms — budget for a
billed key before that run, or expect it to take days of throttling.

See [`.env.example`](.env.example) for the annotated full list.

---

## API

Base URL `/api/v1`. Every response carries a `request_id`; every error uses one
envelope:

```json
{ "request_id": "req_789",
  "error": { "code": "UNSUPPORTED_FILE_TYPE", "message": "Only PDF and DOCX are supported." } }
```

| Method | Path | Purpose | Status |
|---|---|---|---|
| `GET` | `/health`, `/health/ready` | Liveness / dependency readiness | ✅ |
| `POST` | `/auth/signup`, `/auth/login`, `/auth/logout` | Create an account / log in / log out (sets or clears the login cookie) | ✅ |
| `GET` | `/auth/me` | The logged-in user and their workspaces | ✅ |
| `POST` | `/auth/workspaces` | Create an empty workspace | ✅ |
| `POST` | `/auth/workspaces/claim` | Adopt a workspace created before accounts existed | ✅ |
| `POST` | `/documents` | Upload one or more files (partial success per file) | ✅ |
| `GET` | `/documents` | List documents in this workspace | ✅ |
| `GET` | `/documents/{id}` | Ingestion status with per-stage progress | ✅ |
| `DELETE` | `/documents/{id}` | Delete document, file, chunks, and vectors | ✅ |
| `POST` | `/search` | Retrieval only — for eval metrics and ablations | ✅ |
| `POST` | `/chat` | Grounded answer + citations, optionally streamed (SSE). Accepts `history` (follow-ups), `style: simple`, `as_of` | ✅ |
| `GET` | `/answers/{id}` | A saved answer with a live re-check of its evidence | ✅ |
| `POST`/`DELETE` | `/answers/{id}/share` | Make an answer readable by link / revoke it | ✅ |
| `POST` | `/feedback` | Rate an answer | ✅ |
| `GET` | `/feedback/export` | Rated questions as draft gold-set entries (JSONL) | ✅ |
| `GET` | `/insights/deadlines` (`.ics`) | Deadlines, obligations, penalties — or an iCalendar file | ✅ |
| `POST` | `/insights/eligibility` | Check a profile against every scheme's extracted rules | ✅ |
| `POST` | `/documents/{id}/eligibility/rules` | Extract (and cache) a scheme's rules | ✅ |
| `POST` | `/insights/calculate` | Compute an amount from a formula in the documents | ✅ |
| `POST` | `/insights/compare` | Comparison table across documents, every cell cited | ✅ |
| `POST` | `/insights/diff` | Clause-level changes between two versions | ✅ |
| `POST` | `/insights/conflicts` | Near-identical clauses that disagree on a number | ✅ |
| `GET`/`PUT` | `/documents/{id}/timeline` | Effective date and superseding document | ✅ |
| `GET` | `/documents/{id}/faq` | Generated, cited FAQ (Hindi or English) | ✅ |
| `POST` | `/documents/{id}/translate` | Side-by-side translation, a few passages at a time | ✅ |
| `GET` | `/documents/{id}/security` | Planted-instruction / hidden-text scan | ✅ |
| `GET` | `/documents/{id}/pages/{n}/image`, `/highlights` | Rendered page + where a cited passage sits on it | ✅ |

Every endpoint except health, auth, and opening a shared answer requires a
login: the token comes from the httpOnly `polydoc_auth` cookie, or an
`Authorization: Bearer` header for API clients. Each account owns one or more
**workspaces**. The client picks one with the `X-Session-ID` header, but the
server only accepts it if that workspace belongs to the logged-in user; without
the header, the user's most recently used workspace is used.

That scope is applied **inside the database query**, not as a check afterwards,
so a forgotten filter cannot leak another workspace's documents. A request for
another account's workspace or document returns `404`, never `403` — existence
itself is not disclosed.

Interactive docs at `/docs`; Prometheus metrics at `/metrics`.

---

## Evaluation

v1 is "done" only when the measured targets are met on a trilingual gold set of
≥150 Q/A pairs spanning Hindi, English, Hinglish, cross-lingual, and adversarial
out-of-scope questions.

| Metric | Target |
|---|---|
| Retrieval Recall@5 (cross-lingual) | ≥ 0.80 |
| RAGAS faithfulness | ≥ 0.85 |
| RAGAS answer relevancy | ≥ 0.85 |
| Language fidelity | ≥ 0.95 |
| Anti-hallucination correctness | ≥ 0.95 |
| P95 chat latency | ≤ 9 s |

Ablations reported alongside: dense-only vs hybrid vs hybrid+rerank, with/without
Hinglish normalization, chunk-size sweep, and an embedding-model A/B.

Current measured numbers, and what they do and don't show, are in
[`docs/EVALUATION.md`](docs/EVALUATION.md).

A full run (`make eval-full`) takes well over an hour, so every finished
retrieval arm and generated answer is checkpointed to `eval/.cache/checkpoints/`.
If a run is interrupted, `make eval-full-resume` (`run_eval.py --resume`) picks up
where it stopped. Checkpoints are keyed by the corpus, questions, models and
settings, so a resume never mixes in results from a different configuration —
but not by code, so after changing the pipeline run without `--resume`.

---

## Build status

| Batch | Scope | Status |
|---|---|---|
| 1 | Foundation: config, structured logging, error envelope, data model, Docker Compose, health | ✅ |
| 2 | Ingestion: parsing, per-page OCR routing, cleaning, chunking, Celery pipeline, document API | ✅ |
| 3 | Index & retrieval: bge-m3 dense+sparse, Qdrant hybrid + RRF, cross-encoder rerank, `/search` | ✅ |
| 4 | Query & generation: Hinglish dual-query, grounding contract, citations, SSE streaming | ✅ |
| 5 | Next.js UI: upload + live ingestion progress, streamed chat, clickable citations | ✅ |
| 6 | Eval harness, ablations, observability, docs | ⏳ |
| 7 | Trust layer & document intelligence (below) | ✅ |

---

## Ingestion pipeline

`upload → validate → parse → OCR (per page) → clean → chunk → index`

Each stage writes an `ingestion_jobs` row, so `GET /documents/{id}` returns real
progress rather than a spinner:

```
parse    succeeded    197.77 ms
ocr      succeeded     11.25 ms   text layer sufficient on every page
clean    succeeded      6.15 ms
chunk    succeeded     36.21 ms
```

Details worth knowing:

- **File type comes from magic bytes**, never the filename or client MIME type.
  A `.zip` renamed to `.docx` is rejected; the Word-specific part must be present.
- **OCR is routed per page, not per document.** Real Hindi circulars are a
  scanned cover sheet plus born-digital annexures — an all-or-nothing choice
  either wastes minutes of OCR or drops the scanned pages entirely. A page is
  OCR'd when its text layer falls below `OCR__MIN_CHARS_PER_PAGE`, and the result
  is kept only if it beats what the text layer already had.
- **NFC normalisation is the highest-impact Hindi fix.** `क` + nukta and `क़` are
  the same word in different byte sequences; without normalising, they produce
  different embeddings and never match.
- **Furniture stripping refuses to eat body text.** If removing repeated
  headers/footers would discard more than half a page, the page is kept intact —
  losing a header is cosmetic, losing the body is silent data loss.
- **Chunks never start mid-sentence**, and carry the page range plus character
  span that makes a citation clickable back to the source.
- If the Celery broker is unreachable, ingestion runs **inline** via background
  tasks, so a Redis outage degrades throughput instead of dropping uploads.

## Retrieval

`query → embed → hybrid search (dense + sparse, RRF) → cross-encoder rerank → top-N`

- **One Qdrant collection, two named vectors.** `dense` and `sparse` both come
  from a single bge-m3 forward pass, so they cannot drift apart. Fusion runs
  server-side via Qdrant's Query API rather than shipping two candidate lists to
  the client to merge.
- **Learned sparse, not BM25.** BM25 needs language-specific tokenisation and
  stemming, and there is no good Hindi stemmer in the usual stacks. bge-m3's
  lexical weights are multilingual by construction, so exact terms — clause IDs,
  names, numbers — stay retrievable in both scripts.
- **RRF is rank-based on purpose.** Dense cosine and sparse lexical scores live
  on incomparable scales; any weighted sum of raw scores would be arbitrary.
- **Reranking is the precision lever.** A bi-encoder never sees query and
  document together; the cross-encoder scores the pair. It only has to run over
  `top_k` candidates, so the cost is bounded.
- **Scope is a required argument, not an option.** `SearchFilter.session_id` has
  no default, so an unscoped search cannot be expressed. Payload indexes keep
  that filter fast instead of turning it into a post-hoc scan.
- **Graceful degradation** (NFR-5): if the reranker fails to load, retrieval
  order is used; if a query yields no lexical weights, hybrid quietly becomes
  dense.

### Measured on `eval/crosslingual_probe.py` (`make probe-crosslingual`)

7 probes over a bilingual corpus where the answer deliberately lives in the
*other* language, using the real bge-m3 and reranker:

| mode | recall@1 | recall@3 |
|---|---|---|
| dense | **100%** | **100%** |
| sparse | 43% | 43% |
| hybrid (0.75 / 0.25) | 57% | 86% |
| **hybrid + rerank** | **100%** | — |

The interesting result is that **hybrid alone scores below dense alone** on
cross-lingual queries. That is not a bug: lexical overlap between a Hindi query
and an English passage is essentially zero, so the sparse arm contributes noise
on exactly the queries this product exists for. Two consequences, both
implemented:

1. Fusion is **weighted** (dense 0.75 / sparse 0.25) and runs client-side —
   Qdrant's built-in RRF is equal-weight only.
2. The **reranker is what makes hybrid safe**. It recovers 100% recall@1 from an
   86% recall@3 candidate set, which is exactly the division of labour intended:
   retrieval optimises recall, reranking optimises precision.

This is a fast smoke test, not the §12 evaluation — the trilingual gold set and
the full ablation grid land in Batch 6, and should set the final weights.

Ablations from §12.4 are driven straight off `POST /search`:

```bash
curl -X POST localhost:8000/api/v1/search -H 'X-Session-ID: s1' \
  -H 'content-type: application/json' \
  -d '{"query":"पेंशन के लिए कितने साल की सेवा चाहिए?","mode":"hybrid","rerank":true}'
```

`mode` is `dense | sparse | hybrid`; `rerank` toggles the cross-encoder.

## Answering

`query → detect register → dual-query → retrieve → ground → generate → cite`

```bash
curl -X POST localhost:8000/api/v1/chat -H 'X-Session-ID: s1' \
  -H 'content-type: application/json' \
  -d '{"query":"late submission par kitna jurmana lagta hai","stream":false}'
```

**Language fidelity (FR-21).** The answer comes back in the register the
question was asked in — verified live against a real English document:

| question | answer |
|---|---|
| `What LLM evaluation work has this person done?` | English, cited |
| `इस व्यक्ति ने AI मूल्यांकन का क्या काम किया है?` | Devanagari Hindi, cited |
| `is candidate ka experience kya hai, mujhe batao` | `"Candidate ke experience ke baare mein…"` — romanized Hinglish, cited |
| `What is the capital of France?` | `"I couldn't find this in your documents."` |

That last row is the point of the whole grounding contract: the model **knows**
the capital of France and still refuses, because it isn't in the corpus (FR-23,
US4 — the §12.3 anti-hallucination target).

**Hinglish is code-mixed, so transliteration must be too.** `"mujhe is document
ka summary do"` becomes `"मुझे इस document का summary दो"` — English words are
left alone, because mangling `document` into `दोचुमेन्त्` produces a token that
matches nothing and pollutes the query vector. Both the original and the
transliteration are searched, and the candidate lists fused (FR-15).

**Grounding is enforced by us, not requested of the model:**

- nothing retrieved → answer "not found" **without calling the LLM at all**;
- the model signals insufficient context with a fixed sentinel, which never
  reaches the client — it is replaced by the localised message;
- every citation is resolved against the chunks actually sent, and any
  reference to a document that wasn't in the context is **discarded** — a
  fabricated citation is worse than none, since it looks verifiable;
- an answer with no resolvable citation is returned with `grounded: false` so
  the UI can mark it rather than present it as sourced.

Streaming (`"stream": true`) emits SSE: `start`, many `token`, one `done`
carrying citations, usage, and latency.

### Measured latency (NFR-2)

| stage | cold (first query) | warm |
|---|---|---|
| embed + retrieve | 7.4s → **1.3s** | **55 ms** |
| rerank (top-20) | 7.1s → **0.4s** | **310 ms** |
| generation (Gemini free tier) | — | **10–12 s** |

Retrieval comfortably meets the budget. **Generation does not, and that is a
quota constraint rather than a code one:** on this free-tier key,
`gemini-3-flash-preview` takes ~12s to return even a *single* token (measured
directly, with thinking confirmed disabled), and every alternative model on the
key is 429/404. NFR-2's ≤9s P95 needs a billed key or a faster model tier —
nothing in the pipeline changes.

Startup warmup is why the "cold" column improves: Metal compiles its kernels on
first use, so the models are exercised during app startup and the first real
query no longer pays a 40x penalty.

## Beyond question answering

Retrieval answers the question asked. These features act on the documents
themselves, and keep the same contract: every value shows the page it came from.
Deterministic where the problem allows it; where a model has to *read*, it
returns structured JSON with a verbatim quote, and the quote is checked against
the source before the value is shown — unverifiable values are marked, not hidden.

**Trust layer (every chat answer)**

- **Claim check** — each sentence is verified against the passage *it* cites.
  Numbers are compared exactly and language-agnostically; wording by lexical
  overlap, or by the cross-encoder when enabled (the only way to check a Hindi
  answer against an English source — without it such claims say `unchecked`
  rather than guessing).
- **Injection defence** — ingestion scans every chunk and the PDF's rendering
  data (white or sub-2pt text) for instructions aimed at the model, in English,
  Hindi and Hinglish. At query time, flagged passages are withheld.
- **PII masking** — Aadhaar (Verhoeff-validated), PAN, phone, IFSC, e-mail, bank
  account and voter ID are masked in the context sent to a *remote* LLM.
- **Explained abstention** — "not found" says how many documents were searched
  and which passage came closest.
- **Verifiable share links** — answers are stored with a SHA-256 of each cited
  passage; opening a shared link re-hashes them and reports *intact*, *changed*
  or *deleted*.
- **Multi-turn** — follow-ups ("aur uska penalty?") are rewritten into a
  standalone question *before* retrieval, replying in the register the user typed.
- **Plain-language mode**, **voice input/read-aloud** (browser Web Speech API,
  `hi-IN`/`en-IN`), **thumbs up/down** exported as draft gold questions, and an
  **answer cache** keyed on the question *and* a fingerprint of the corpus, so a
  new upload can never be answered from a stale entry.

**Document tools (the "Document tools" tab)**

| Tool | How it works |
|---|---|
| Deadlines → calendar | Rule-based date extraction (Indian day-first, Hindi month names, Devanagari digits); each date classified from the words *around it*, so "submit by 15.04.2025 per letter dated 01.01.2025" yields one deadline and one issue date. `.ics` export. |
| Eligibility checker | The model extracts each condition as a typed rule (field, operator, value, quote) once per scheme; your profile is evaluated **as code**. Missing facts yield "need more details", never a guess. |
| Formula calculator | The model transcribes the formula; an AST-restricted evaluator computes it and shows the working. |
| Compare | One row per document, one cited cell per attribute. |
| Changes / conflicts | Sentence-level alignment with paired edits, so a reworded clause reads as *modified*, and "20 → 15 years" is called out as a number change. The same matcher flags documents that disagree. |
| In force | Mark a circular as superseded or set its effective date; chat then answers from documents in force (or `as_of` a past date). The document's own "w.e.f." date is offered as a suggestion. |
| FAQ, bilingual reader, security scan | Generated FAQ with verified quotes; side-by-side Hindi↔English translation; the ingestion scan result. |

**Source viewer** — "View on the page" renders the cited PDF page with the passage
highlighted: text-layer search in five-word windows, or Tesseract word boxes on
scanned pages.

**Offline mode** — `LLM__PROVIDER=ollama` runs generation on a local model.
Embeddings and reranking are already local, so nothing leaves the machine.

## Interface

A two-column workspace: documents on the left, conversation on the right.

- **Upload** (FR-26) — drag-and-drop, and progress reflects the *real* pipeline
  (`Reading document → Running OCR → Splitting into passages → Building the
  index`) rather than an indeterminate spinner. A file rejected for type or size
  is reported per file without failing the rest of the batch.
- **Citations** (FR-28, US3) — the model's `[policy.pdf p.4]` markers become
  numbered chips inline in the answer; clicking one expands the source passage.
  **A citation the backend could not verify is rendered as plain text, never as
  a clickable chip** — an unverifiable reference must not look interactive.
- **Trust signals** — every settled answer carries a `Grounded` or `Unverified`
  badge, the detected language, latency, and token count. OCR-derived documents
  are badged with the share of pages that needed it.
- **Streaming** (FR-25/27) — tokens render as they arrive with a live caret;
  auto-scroll follows the stream but never yanks the view if you have scrolled
  up to read.
- **Devanagari** (NFR-10) — Noto Sans Devanagari is loaded explicitly rather
  than left to OS fallback (which mis-renders matras and conjuncts on many
  Windows installs), with taller leading on any element that can hold Hindi.
- **Theme** — light/dark with an inline pre-paint script so there is no flash,
  and both palettes were picked to meet WCAG AA contrast.
- **Empty and error states** (FR-30) — distinct copy for "no documents yet",
  "upload one to begin asking", API-unreachable, and per-file rejection.

- **Accounts and workspaces** — sign up or log in at `/signup` / `/login`; the
  login is an httpOnly cookie that page scripts cannot read. The header's
  workspace switcher lists your workspaces with their document counts, and
  "New workspace" creates one that is genuinely empty, because the backend
  filters on it inside the query. Documents uploaded before accounts existed
  are claimed automatically by the first account to log in from that browser.

## Project layout

```
backend/
  app/
    core/         config, logging, errors, request context, device selection,
                  password hashing + JWT
    db/           SQLAlchemy models, sessions, bootstrap
    api/v1/       routers (incl. auth: signup, login, workspaces)
    services/     accounts + workspace ownership, documents, answers
    ingestion/    parsing, OCR, cleaning, chunking      (Batch 2)
    retrieval/    embeddings, vector store, rerank      (Batch 3)
    generation/   prompt contract, LLM providers, follow-up rewriting, answer cache
    intelligence/ claim check, PII, injection scan, deadlines, eligibility,
                  formula calculator, version diff, highlighting
    workers/      Celery app and tasks                  (Batch 2)
  tests/
frontend/
  src/app/        layout, page shell, login/signup, theme tokens
  src/components/ document panel, chat panel, answer + citations,
                  auth form, workspace switcher
  src/lib/        typed API client, SSE reader, auth/theme stores
eval/             gold set, harness, ablations, checkpoints (Batch 6)
scripts/          LLM key check, model download, macOS setup
docs/PRD.md       product requirements
```

---

## Security & privacy

Documents are scoped per workspace, every workspace belongs to one account,
and that filter is enforced at the retrieval layer, not just the API surface.
Passwords are stored as argon2id hashes; login tokens are signed JWTs in an
httpOnly cookie; repeated failed logins from one email+IP are rate-limited.
Secrets come from the environment only. Hard delete removes the file, its rows,
and its vectors. Aligned with India DPDP Act principles; see §16 of the PRD.

Personal identifiers are masked before context reaches a remote LLM, and
`LLM__PROVIDER=ollama` keeps generation on the machine entirely. Uploaded
documents are scanned for planted model instructions and hidden text, and
flagged passages never reach the model. Answer snapshots are private until
explicitly shared; a share link is an unguessable capability and can be revoked.
