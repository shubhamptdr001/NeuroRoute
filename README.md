# NeuroRoute: Self-Optimizing AI Inference Architecture

![NeuroRoute](assets/neuroroute-logo.png)

## 1. Introduction

NeuroRoute is an adaptive LLM inference orchestration system built with Python, FastAPI, Groq API, FAISS, Sentence Transformers, and Streamlit. Instead of sending every prompt to a single expensive frontier model, NeuroRoute inspects each incoming request for complexity, reasoning signals, document grounding needs, arithmetic/statistical tool triggers, and optional image inputs—then dynamically selects an execution path across a small fast model (`openai/gpt-oss-20b`), an advanced reasoning model (`openai/gpt-oss-120b`), local FAISS vector retrieval, or deterministic Python tools, followed by verification, heuristic confidence evaluation, and controlled escalation.

---

## 2. Problem Statement

Most AI applications route every user prompt—from trivial factual lookups to multi-step system design or arithmetic—through a single large, high-cost LLM:

- **Unnecessary cost and token waste:** Simple definitions or two-sentence summaries do not require frontier-scale reasoning models.
- **Avoidable latency:** Running a large model with unconstrained reasoning on simple tasks slows down user-facing responses.
- **Accuracy gaps on specialized tasks:** Pure text generation without grounding risks hallucinations on private PDFs and precision errors on numeric calculations.
- **Balancing speed, cost, and quality:** Teams need a transparent, inspectable way to cut inference spend and tail latency on straightforward prompts while reserving deeper compute, RAG grounding, and verification for complex or high-stakes requests.

---

## 3. Proposed Solution

NeuroRoute introduces a deterministic, telemetry-backed adaptive inference pipeline (`backend/service.py`) wrapped in a FastAPI backend (`backend/main.py`) and interactive Streamlit dashboard (`frontend/app.py`):

1. **Complexity & Intent Analysis (`backend/complexity.py`):** Scores each query on a `0–10` scale and classifies signals (`reasoning_required`, `needs_rag`, `needs_tool`, `needs_vision`, `needs_verification`, `exclude_rag`).
2. **Dynamic Path Selection (`backend/planner.py`):** Routes the request into one of four primary execution paths—**PATH A (Simple)**, **PATH B (Knowledge / RAG)**, **PATH C (Complex Reasoning)**, or **PATH D (Deterministic Tool)**—plus **PATH VISION** when an image is attached.
3. **Verification & Grounding Checks (`backend/service.py`, `backend/confidence.py`):** Applies path-appropriate verification (structural check, RAG citation & audit check, small-tier LLM review with bounded targeted repair on flagged PATH C outputs, or deterministic numeric matching).
4. **Confidence Evaluation & Controlled Escalation (`backend/confidence.py`):** Computes a heuristic confidence score (`0.05–0.98` against threshold `0.72`) and performs at most one automatic escalation (`MAX_ESCALATIONS=1`) from `small` tier to `ADVANCED_MODEL` when warranted—never issuing redundant `advanced`-to-`advanced` escalations.
5. **Fixed vs. Adaptive Benchmarking (`backend/benchmark.py`):** Compares Adaptive NeuroRoute side-by-side against a Fixed Baseline (`openai/gpt-oss-120b` on every query) across latency, tokens, estimated cost, escalation rate, and an automated quality rubric.

---

## 4. System Architecture

The diagram below reflects the actual request and telemetry flow implemented across `frontend/app.py`, `backend/main.py`, `backend/complexity.py`, `backend/planner.py`, `modules/`, `backend/confidence.py`, and `backend/service.py`:

```mermaid
flowchart TD
    U["User Query / PDF / Image"] --> UI["Streamlit Frontend (frontend/app.py · localhost:8501)"]
    UI -->|"/api/upload_pdf (optional PDF)"| UP["PDF Extract, Chunk & FAISS Index (modules/retrieval.py)"]
    UI -->|"POST /api/infer"| API["FastAPI Backend (backend/main.py · 127.0.0.1:8000)"]
    API --> CE["Complexity Estimator (backend/complexity.py)"]
    CE --> AR["Adaptive Router & Plan Generator (backend/planner.py)"]

    AR -->|"PATH_A_SIMPLE"| PA["Small Model: GPT-OSS 20B (reasoning_effort=low) -> Structural Check"]
    AR -->|"PATH_B_KNOWLEDGE"| PB["FAISS IndexFlatIP + all-MiniLM-L6-v2 Top-K -> Small or Advanced LLM -> RAG Grounding + Small-Tier Audit"]
    AR -->|"PATH_C_COMPLEX"| PC["Advanced Model: GPT-OSS 120B -> Small-Tier LLM Verifier (+ Bounded Small-Tier Repair if Flagged)"]
    AR -->|"PATH_D_TOOL"| PD["Safe Python Tool (modules/tool_engine.py) -> Small or Advanced LLM -> Deterministic Tool Check"]
    AR -->|"PATH_VISION (if image)"| PV["Vision Model (qwen/qwen3.8-27b)"]

    PA --> CONF["Confidence Evaluator (backend/confidence.py)"]
    PB --> CONF
    PC --> CONF
    PD --> CONF
    PV --> CONF

    CONF -->|"Live small tier & below threshold / flagged / RAG or tool gap"| ESC["Single Controlled Escalation -> GPT-OSS 120B + Re-Check"]
    CONF -->|"Sufficient or already advanced tier"| OUT["Final Answer, Stage Timings, Cost & Execution Graph"]
    ESC --> OUT
```

---

## 5. Four Execution Paths

| Path | Trigger Conditions | Default Model Tier | Verification Mechanism | Primary Advantage |
|---|---|---|---|---|
| **PATH A — Simple** | Low complexity (`score <= 2`), no RAG, tool, reasoning, or vision | `SMALL_MODEL` (`openai/gpt-oss-20b`) | Zero-LLM lightweight structural & uncertainty check | Lowest token cost and avoids extra verification LLM latency |
| **PATH B — Knowledge (RAG)** | Explicit document/PDF/resume query (or doc hint with upload, unless excluded) | `SMALL_MODEL` (or `ADVANCED_MODEL` if complex/reasoning) | Deterministic citation & unsupported-term guard + small-tier RAG grounding audit | Grounded answers with `[Passage N \| Page P]` citations |
| **PATH C — Complex** | Reasoning terms, multi-step structure, or `score >= 3` (without RAG/tool) | `ADVANCED_MODEL` (`openai/gpt-oss-120b`) | Small-tier LLM review (`PASS`/`FLAG`) + bounded small-tier recovery when justified | Deep structured analysis with lower output bloat than unguided fixed runs |
| **PATH D — Tool** | Arithmetic or statistical operations (`average`, `median`, `sum`, `percentage`, etc.) | `run_safe_tool` + `SMALL_MODEL` (or `ADVANCED_MODEL` if complex) | Deterministic comparison against computed tool output | Eliminates LLM arithmetic hallucination before natural-language explanation |

*(Note: When an image is supplied in the UI or API, `select_computational_path` routes to **`PATH_VISION`** using `VISION_MODEL`, configured by default as `qwen/qwen3.8-27b`.)*

### PATH A — Simple Inference
- **Purpose:** Fast, concise 2–4 sentence answers for straightforward factual definitions and short summaries.
- **Execution Flow:** `estimate_complexity` returns `LOW` without retrieval or tool flags; `select_model_tier` picks `small` (`openai/gpt-oss-20b`) with `reasoning_effort="low"` (unless the user explicitly requests `"in detail"` / `"step by step"`).
- **Verification:** Performs a local structural length and uncertainty-marker check (`>= 20` chars, no refusal markers) with **zero additional LLM calls**.

### PATH B — Knowledge / RAG
- **Indexing & Retrieval (`modules/retrieval.py`):**
  1. Uploaded PDFs (`/api/upload_pdf`) are parsed page-by-page with `pypdf`, normalized (`clean_document_text`), and split into overlapping chunks (`RAG_CHUNK_SIZE=800`, `RAG_CHUNK_OVERLAP=150`).
  2. Chunks are encoded into L2-normalized float32 embeddings using `sentence-transformers/all-MiniLM-L6-v2` and indexed with FAISS `IndexFlatIP` (persisted to `data/indexes/<index_id>/vectors.faiss` and `metadata.json` with SHA-256 content-fingerprint reuse). If embeddings or FAISS are unavailable, the retriever falls back safely to BM25 lexical scoring.
  3. At inference time, the top `RAG_TOP_K` (default `4`) passages are formatted with `[Passage N | Source | Page P | Score]`.
- **Grounding & Citations (`backend/confidence.py`, `backend/service.py`):**
  - System prompts require strict inline `[Passage N | Page P]` citations and an explicit `"Not mentioned in the uploaded document."` / `"Not mentioned in the uploaded resume."` fallback when evidence is missing.
  - `verify_rag_grounding()` validates citation indices, checks missing citations, and scans factual text against `COMMON_TECH_TERMS` absent from retrieved chunks; in live mode, `_run_rag_grounding_audit()` performs a compact `low`-effort small-tier audit.

### PATH C — Complex Reasoning
- **Purpose:** Multi-step analysis, architectural trade-offs, system design, and complex technical comparisons.
- **Execution Flow:** Routed directly to `ADVANCED_MODEL` (`openai/gpt-oss-120b`) with structured system guidance covering design alternatives, request/data-freshness flow, consistency vs. availability trade-offs, and bottlenecks/mitigations.
- **Verification & Bounded Recovery:** Runs `_run_llm_verification()` on `SMALL_MODEL` (`reasoning_effort="low"`) over a bounded preview (up to `2800` chars using head + midpoint + tail slicing for long answers). If flagged for an actionable defect on the `advanced` tier, `_run_targeted_correction()` performs at most **one** bounded `small`-tier repair followed by mandatory re-verification—never calling `ADVANCED_MODEL` again automatically and never marking an answer `"passed"` without passing re-verification.

### PATH D — Deterministic Tool Execution
- **Supported Operations (`modules/tool_engine.py`):** `mean` / `average`, `median`, `population standard deviation`, `percentage`, `sum` / `total`, `product` / `multiply`, and `divide` on numbers extracted safely via regex. Arbitrary code execution (`eval`/`exec`) is never used.
- **Execution Flow:** `run_safe_tool(query)` computes the exact result first, passes `Verified tool result: <op> = <value>` to the LLM to explain concisely without inventing numbers, and marks verification `"passed"` deterministically when the tool succeeds and the answer references the computed value.

---

## 6. Models and Technologies

All technologies below are verified directly in `requirements.txt`, `backend/`, `frontend/`, `modules/`, and the project virtual environment:

| Component | Technology / Package | Role in NeuroRoute |
|---|---|---|
| **Language** | Python (`3.12.6` verified) | Core backend, routing, RAG, tooling, and test suite |
| **API Server** | FastAPI (`0.165.0`), Uvicorn (`0.55.0`), Pydantic (`2.14.4`) | REST endpoints (`/health`, `/api/upload_pdf`, `/api/infer`, `/api/benchmark`) and typed request/response validation |
| **Dashboard UI** | Streamlit (`1.68.0`), Pandas (`3.1.2`), Requests (`>=2.32.0`) | Interactive Playground, Live Execution Telemetry (ECharts & Mermaid), Fixed-vs-Adaptive Benchmark tab, CSV/JSON exports |
| **LLM Inference** | Groq Python SDK (`groq 1.7.0`) | Live Chat Completions client with thread-safe HTTP client-pool caching (`_CLIENT_CACHE`), `REQUEST_TIMEOUT=90s`, and `max_retries=2` |
| **Small Tier LLM** | `openai/gpt-oss-20b` (default `SMALL_MODEL`) | Fast execution for PATH A, simple PATH B/D queries, RAG grounding audits, verification, and bounded PATH C repairs |
| **Advanced Tier LLM** | `openai/gpt-oss-120b` (default `ADVANCED_MODEL`) | Complex reasoning (PATH C), controlled escalation target, and Fixed Baseline comparison |
| **Vision Tier LLM** | `qwen/qwen3.8-27b` (default `VISION_MODEL`) | Multimodal inference when an image is uploaded (`PATH_VISION`) |
| **Embeddings & ML Runtime** | `sentence-transformers` (`6.3.0`, `all-MiniLM-L6-v2`), PyTorch (`torch 2.15.0`), NumPy (`2.5.5`) | Local dense text embeddings cached in memory and persisted under `data/models/` |
| **Vector Search** | `faiss-cpu` (`1.16.0`) | Exact inner-product (`IndexFlatIP`) cosine similarity search over L2-normalized chunk vectors |
| **Document & Image Parsing** | `pypdf` (`7.2.0`), `Pillow` (`>=10.4.0`), `python-multipart` | Page-level selectable PDF text extraction and multipart file upload handling |
| **Config & Testing** | `python-dotenv`, `pytest` (`9.2.0`) | `.env` management with mtime hot-reload (`refresh_if_env_changed`) and automated unit/integration/regression tests |

---

## 7. Adaptive Routing and Optimization Mechanics

- **Complexity Scoring (`backend/complexity.py`):**
  - `+1` if word count `> 35`; `+1` extra if `> 75`
  - `+1` if multi-step cues or multiple `?` marks appear with `> 14` words
  - `+3` if analytical/reasoning keywords match (`analyze`, `compare`, `design`, `trade-off`, `architecture`, `scalability`, etc.)
  - `+2` for explicit document/RAG references (automatically disabled if explicit exclusion phrasing such as *"without using the document"* or *"general knowledge only"* is present)
  - `+2` for deterministic calculation/statistics keywords or arithmetic expressions
  - `+2` for image input; `+1` for explicit verification terms (`verify`, `validate`, `prove`)
  - Complexity levels: `LOW` (`<= 2`), `MEDIUM` (`3–5`), `HIGH` (`>= 6`), capped at `10`.
- **Execution & Latency Optimization (`backend/service.py`, `modules/llm_engine.py`, `modules/retrieval.py`):**
  - **Pooled Groq HTTP Client:** `_get_pooled_groq_client()` reuses a thread-safe `Groq` HTTPX connection pool across requests (`client_cache_hit` reports SDK client-pool reuse—**not** LLM response caching; every query still executes a live inference call).
  - **Retrieval Warm-Up & Caching:** FastAPI startup triggers `warmup_retrieval_async()`, `run_benchmark_suite` pre-warms the embedder before timing document QA queries, and content-fingerprinted FAISS indexes plus query embeddings are cached in memory (`_EMBEDDER_CACHE`, `_INDEX_CACHE`, `_QUERY_EMBED_CACHE`).
  - **Empty-Content Safety Retry:** Reasoning models (`gpt-oss`) share `max_completion_tokens` (`2048` small / `4096` advanced) between internal reasoning and final text. If `finish_reason == "length"` yields empty visible content, `LLMEngine.generate()` retries once with a larger completion budget (up to `8192`) and `reasoning_effort="low"`.
- **Confidence & Escalation Policy (`backend/confidence.py`):**
  - Computes `score` in `[0.05, 0.98]` from answer completeness/non-refusal, execution mode/tier, RAG retrieval relevance/overlap/grounding, deterministic tool consistency, and verification outcome.
  - `evaluate_escalation_policy()` escalates at most once (`MAX_ESCALATIONS=1`) when `AUTO_ESCALATE=true`, `is_live=True`, and `tier != "advanced"` for provider failure, short/empty response (`< 20` chars), explicit uncertainty, flagged verification, failed RAG grounding, low tool consistency, or low confidence (`< 0.72`) on non-trivial requests.
  - Healthy `PATH_A_SIMPLE` answers and responses already executed on `tier == "advanced"` never trigger unnecessary escalation.

---

## 8. Benchmark Results

`backend/benchmark.py` defines a **20-query** evaluation dataset (`BENCHMARK_DATASET`, `Q01`–`Q20` across all six categories) and supports both a **6-query quick sample** (`limit=6`) and the **full 20-query suite** (`limit=None` / `20`) via the UI and `/api/benchmark`.

The figures below are from a specific **6-query LIVE benchmark run** (`Q01`–`Q06`, `use_verification=True`), comparing **Adaptive NeuroRoute** against **Fixed Baseline (`openai/gpt-oss-120b` on every query)**. These represent a specific benchmark run rather than universal performance guarantees.

| Metric | Adaptive NeuroRoute | Fixed Baseline (`GPT-OSS 120B`) | Observed Comparison |
|---|---|---|---|
| **Average latency** | `2105.01 ms` | `2538.13 ms` | **`17.06%` faster** average |
| **Median latency** | `1602.76 ms` | `872.83 ms` | Fixed Baseline had a lower median latency (873 ms) than Adaptive NeuroRoute (1603 ms) in this six-query benchmark run. |
| **Estimated total cost** | `$0.00301380` | `$0.00497249` | **`39.39%` lower** estimated cost |
| **Automated quality score** | `0.9125` | `0.8833` | `+0.0292` higher on rubric |
| **Total tokens (in + out)** | `7307` | `6491` | `+816` tokens (small-tier verification/RAG prompts) |
| **Escalation rate** | `0%` (`0/6`) | Not applicable | No escalations triggered |

### Important Benchmark Disclosures

- **Estimated USD Cost Only:** Costs are calculated from configurable illustrative per-1M-token rates in `backend/config.py` (`small`: `$0.05` in / `$0.08` out; `advanced`: `$0.59` in / `$0.79` out; `vision`: `$0.18` in / `$0.18` out)—**not** live Groq billing statements.
- **Automated Heuristic Quality Rubric:** Quality (`0.0–1.0`) is computed deterministically in `backend/benchmark.py` (`inspect_answer_quality`) using numeric matching for math queries and expected-concept substring/plural-boundary checks (`0.70` weight) + length/non-refusal completeness (`0.30` weight) for text queries. It is **not** human expert evaluation and can penalize valid synonyms or hyphenation variants.
- **Average vs. Median Latency:** Faster average latency does **not** mean every individual query is faster. In this six-query run, Adaptive achieved lower average latency (`2105.01 ms` vs `2538.13 ms`) while Fixed Baseline had a lower median latency (`872.83 ms` vs `1602.76 ms`), as adaptive steps such as document retrieval and additional verification can introduce per-query overhead.
- **Dependence on Live Provider & Prompt Conditions:** Latencies, token counts, and rubric hits vary across live Groq API runs due to upstream model sampling and queue conditions.

---

## 9. Example Demonstrations

| Prompt Example | Expected Route | Target Model / Tools | Observed Pipeline Behavior |
|---|---|---|---|
| `"What is Python?"` | `PATH_A_SIMPLE` | `openai/gpt-oss-20b` (`small`) | Complexity `0/10` (`LOW`); `reasoning_effort="low"`; zero-LLM structural check; no RAG/tool overhead. |
| `"Explain FedAvg using the uploaded document."` *(with PDF uploaded)* | `PATH_B_KNOWLEDGE` | FAISS (`all-MiniLM-L6-v2`) + `openai/gpt-oss-20b` | `needs_rag=True` retrieves Top-K chunks with page numbers, enforces `[Passage N \| Page P]` citations, and runs deterministic + small-tier grounding checks. *(Without an uploaded PDF or document phrasing, `"What is FedAvg?"` routes via `PATH_A_SIMPLE`.)* |
| `"Explain consistency, latency, and scalability trade-offs in a distributed rate limiter."` | `PATH_C_COMPLEX` | `openai/gpt-oss-120b` (`advanced`) + `20B` verifier | Keywords (`trade-offs`, `scalability`) score `>= 3` (`MEDIUM`); answers with structured 4-part design analysis and runs low-effort small-tier verification. |
| `"Calculate the average of 12, 18, 25, and 30."` | `PATH_D_TOOL` | `run_safe_tool` + `openai/gpt-oss-20b` | Computes `mean = 21.25` deterministically before LLM explanation; verification confirms `21.25` matches the tool result. |

### Sample API Call (`POST /api/infer`)

```json
{
  "query": "Calculate the average of 12, 18, 25 and 30.",
  "force_demo": false,
  "use_verification": true
}
```

Example abbreviated response schema (`InferenceResponse` in `backend/schemas.py`):

```json
{
  "request_id": "req_e50c5bc1c7",
  "path_id": "PATH_D_TOOL",
  "path_name": "PATH D — Tool-Based",
  "model_used": "openai/gpt-oss-20b",
  "mode": "live",
  "complexity_score": 2,
  "complexity_level": "LOW",
  "confidence": 0.98,
  "escalated": false,
  "final_verification_status": "passed",
  "route": [
    "safe_python_tool",
    "small_llm",
    "answer_verification",
    "confidence_and_termination"
  ]
}
```

---

## 10. Installation and Setup (Windows)

> Note: Users must provide their own Groq API key (`GROQ_API_KEY`) for live model inference. Without a key, **Local Demo Mode** can still be toggled explicitly in the UI to test routing, FAISS retrieval, and safe Python tools with simulated responses.

1. **Clone the repository and navigate into the folder:**
   ```powershell
   git clone <your-repository-url>
   cd NeuroRoute
   ```
   *(Or open the NeuroRoute project folder directly on your computer.)*

2. **Create and activate a Python virtual environment:**
   ```powershell
   py -3 -m venv .venv
   .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```powershell
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

4. **Create `.env` from `.env.example` and add your Groq API key:**
   ```powershell
   copy .env.example .env
   ```
   Edit `.env` and replace the placeholder key with your own key:
   ```env
   GROQ_API_KEY=your_actual_groq_api_key

   SMALL_MODEL=openai/gpt-oss-20b
   ADVANCED_MODEL=openai/gpt-oss-120b
   VISION_MODEL=qwen/qwen3.8-27b

   APP_MODE=auto
   MAX_ESCALATIONS=1
   REQUEST_TIMEOUT=90
   API_BASE_URL=http://127.0.0.1:8000
   ```
   Never share or commit `.env`.

---

## 11. Running the Project

### Option 1: One-Click Windows Launcher (`RUN_NEUROROUTE.bat`)

Double-click `RUN_NEUROROUTE.bat` or run it from Command Prompt / PowerShell:

```bat
RUN_NEUROROUTE.bat
```

The launcher script automatically:
1. Creates `.venv` if missing and installs `requirements.txt` if required packages are absent.
2. Copies `.env.example` to `.env` if `.env` does not exist yet.
3. Stops any stale listener processes on ports `8000` and `8501`.
4. Starts the FastAPI server (`127.0.0.1:8000`) and waits for `/health` via `scripts/wait_for_api.py`.
5. Starts the Streamlit dashboard on `http://localhost:8501`.

### Option 2: Manual Startup (Two Terminals)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
*(Alternatively: `.venv\Scripts\python.exe -m backend`)*

**Terminal 2 — Streamlit Frontend (`http://localhost:8501`):**
```powershell
.venv\Scripts\python.exe -m streamlit run frontend\app.py --server.port 8501
```

### Local Endpoints & Troubleshooting

- **Frontend Dashboard:** `http://localhost:8501`
- **Backend API & Docs:** `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/docs`
- **Common Troubleshooting:**
  - *Configuration error on live queries:* Verify `GROQ_API_KEY` in `.env` is valid and active (or toggle **Force demo mode** in the sidebar to test offline routing/RAG).
  - *Port already in use:* Run `RUN_NEUROROUTE.bat` or free ports `8000` / `8501`.
  - *First-time RAG delay:* On first launch without cached local weights in `data/models/`, `SentenceTransformer` downloads `all-MiniLM-L6-v2` from Hugging Face before caching it locally.
  - *Empty PDF text warning:* `pypdf` extracts selectable text only; scanned image-only PDFs require external OCR beforehand.

---

## 12. Project Structure

```text
NeuroRoute/
├── backend/
│   ├── __init__.py
│   ├── __main__.py        # Uvicorn entrypoint (127.0.0.1:8000)
│   ├── benchmark.py       # Fixed vs Adaptive 20-query suite, rubric, summary & CSV/JSON export
│   ├── complexity.py      # Query complexity scoring & signal detection
│   ├── confidence.py      # Heuristic confidence scoring, RAG grounding checks & escalation policy
│   ├── config.py          # .env loading, hot-reload, model IDs, thresholds & pricing rates
│   ├── main.py            # FastAPI app, startup RAG warmup, /health & /api/* endpoints
│   ├── metrics.py         # Per-tier USD cost estimation helpers
│   ├── planner.py         # Path selection (A/B/C/D/Vision), execution plans & Mermaid graph builder
│   ├── schemas.py         # Pydantic request/response contracts
│   └── service.py         # End-to-end orchestration, verification, recovery & stage timings
├── frontend/
│   └── app.py             # Streamlit UI (Playground, Execution Dashboard, Benchmark, System Health)
├── modules/
│   ├── __init__.py
│   ├── llm_engine.py      # Groq SDK wrapper, pooled HTTP client, token-budget retry & error mapping
│   ├── retrieval.py       # pypdf extraction, chunking, all-MiniLM-L6-v2, FAISS IndexFlatIP & BM25 fallback
│   └── tool_engine.py     # Safe deterministic arithmetic & statistics evaluator
├── scripts/
│   └── wait_for_api.py    # Polls /health during startup in RUN_NEUROROUTE.bat
├── tests/
│   ├── conftest.py
│   ├── test_benchmark_audit.py          # Benchmark aggregation, CSV export, prompt & recovery audits
│   ├── test_core.py                     # Core routing & empty retrieval safety
│   ├── test_integration.py              # FastAPI TestClient & Streamlit AppTest integration flows
│   ├── test_rag_grounding_and_routing.py # Citation validation, unsupported-term guard & RAG exclusions
│   ├── test_routing_regression.py       # Simple/complex/uncertainty escalation & metadata regressions
│   └── test_unit.py                     # Env config, chunking, FAISS search, tool math & confidence
├── data/
│   ├── indexes/           # Persisted FAISS indexes (.gitignore excludes generated indexes)
│   ├── models/            # Local SentenceTransformer cache (.gitignore excluded)
│   └── uploads/
├── .env.example           # Safe template environment configuration
├── .gitignore             # Excludes .env, .venv/, caches, indexes, models & uploads
├── CHANGELOG_UPGRADE.txt  # Upgrade notes
├── README.md
├── requirements.txt       # Project dependencies
├── RUN_NEUROROUTE.bat     # Windows one-click launcher
└── START_HERE.txt         # Quickstart instructions
```

---

## 13. Testing

Run the automated test suite inside the virtual environment:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

*(Note: Automated tests mock external Groq calls and/or embedder models so they run safely offline without spending API quota or triggering live benchmarks.)*

- **Coverage across `tests/`:**
  - `test_core.py`: Path A/B/C/D/Vision routing and safe empty-retrieval handling.
  - `test_unit.py`: CWD-independent `.env` loading, secret-safe key checks, chunking, FAISS indexing/search, safe tool execution, confidence/escalation signals, and error handling.
  - `test_integration.py`: FastAPI `/health`, `/api/infer`, `/api/upload_pdf`, `/api/benchmark` (`TestClient`) and Streamlit UI flows (`AppTest`).
  - `test_rag_grounding_and_routing.py`: Hallucinated tech-term detection/repair, explicit `"Not mentioned"` handling, passage citation validation, and document-exclusion routing.
  - `test_routing_regression.py`: No unnecessary escalation on simple queries, verification ON/OFF behavior, empty/uncertain escalation triggers, and UI telemetry consistency.
  - `test_benchmark_audit.py`: Latency/cost/quality aggregation formulas, CSV-vs-dashboard parity, `include_answers` opt-in safety, pooled HTTP client reuse, and bounded PATH C flagged-recovery behavior.
- **Latest reported test run:** `58 passed, 0 failed, 0 skipped` (reported from the offline automated suite prior to documentation updates).

---

## 14. Limitations and Future Improvements

### Current Limitations
- **Estimated Pricing Only:** Cost values depend on static per-1M-token rates in `backend/config.py`, not live Groq invoice data.
- **Heuristic Quality & Confidence:** Both benchmark quality scores (`inspect_answer_quality`) and runtime confidence (`evaluate_confidence`) use deterministic heuristics—not human evaluation or calibrated statistical probabilities.
- **Volatile Session Storage:** Request history and benchmark run outputs (`st.session_state`) are stored in memory only; exported CSVs omit full answer text unless explicitly opted in.
- **No OCR for Scanned PDFs:** `pypdf` extracts selectable text only; image-based PDFs require external OCR.
- **Provider & Sampling Variability:** Live inference quality, token volume, and latency remain sensitive to external Groq availability, rate limits, and model non-determinism.
- **No Response Streaming:** Backend `/api/infer` and the Streamlit Playground return complete responses after verification rather than streaming tokens incrementally.

### Future Improvements
- Persistent database/file storage (e.g., SQLite) for historical request traces, benchmark runs, and post-hoc answer lookup by `request_id`.
- Streaming token output in FastAPI and Streamlit alongside asynchronous background verification telemetry.
- OCR preprocessing integration (e.g., Tesseract or vision-assisted page extraction) for scanned image-only PDFs.
- Hybrid dense FAISS + BM25 reciprocal-rank fusion (instead of BM25 as fallback-only) and semantic evaluation / LLM-as-judge options alongside the deterministic rubric.

---

## 15. Security and Configuration

- **Secret Protection:** `.env` is excluded via `.gitignore` alongside `.venv/`, `__pycache__/`, `data/models/`, `data/indexes/*`, and `data/uploads/*`.
- **Safe Key Handling:** `backend/config.py` validates `GROQ_API_KEY` against whitespace and placeholder values (`is_configured_api_key`) and never returns raw keys from `/health` or error messages.
- **CORS & Upload Safety:** FastAPI restricts browser CORS origins to `http://localhost:8501` and `http://127.0.0.1:8501`. Answer text in exported benchmark CSVs is disabled by default (`include_answers=False`) so user/document responses are not inadvertently exported.
- **No Arbitrary Code Execution:** `modules/tool_engine.py` uses explicit regex number extraction and built-in `statistics` functions rather than `eval` or `exec`.

---

## 16. Author and Project Information

- **Project:** NeuroRoute
- **Author:** Shubham Patidar
- **License:** No license file (`LICENSE`) is currently specified in this repository.
- **Contributions:** Contributions are welcome via pull requests or issue reports once hosted on GitHub. Please ensure new features preserve existing routing tests and never commit `.env` files or API credentials.
- **Contact:** Please use GitHub issues or repository discussions once published.
