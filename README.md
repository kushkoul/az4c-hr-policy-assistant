# AZ4C HR Policy Assistant (Level 4)

A lightweight, explainable, and reproducible HR policy assistant for **Tarangini Softworks**. It answers employee questions **exclusively from the generated employee handbook**, cites the exact policy section (e.g., `"4.2 Earned leave"`), and safely refuses unsupported questions or prompt-injection attempts with `"The handbook does not cover this. Please ask HR."`.

---

## Problem Statement

Tarangini Softworks has a 25-chapter, 118-section Markdown employee handbook (`data/handbook.md`) containing personalized leave entitlements, monetary allowances, Markdown tables, exceptions, cross-references, and superseded policies in Appendix A.

The assistant must:
1. Answer **only** from the active handbook loaded via `load_handbook()` (supporting unseen `$HANDBOOK_PATH` files with different numbers).
2. Cite the exact **section** (`"X.Y Title"`, or the first part's section for two-part questions).
3. Never return superseded policies from **Appendix A** (`A.1`–`A.4`).
4. Refuse unsupported questions and prompt-injection attempts with `"Please ask HR"` and `section=None`.

---

## Features

- **Zero external runtime dependencies**: Built purely with the Python 3.14 standard library (`pytest` only for testing).
- **Section-aware & table-aware Markdown parsing**: Preserves `##` chapter intros (including Chapter 11's insurance table), `###` sections, structured Markdown tables (`ParsedTable` with row/column association), worked examples, cross-references, Appendix A superseded flags, and Appendix B abbreviations.
- **Hybrid lexical retrieval**: Combines Okapi BM25 ($3\times$ title weighting), exact section-ID/title matching, Appendix B abbreviation expansion, light stemming, HR synonym expansion, multi-part clause decomposition, and 1-hop cross-reference expansion.
- **Strict grounding & safe table lookup**: SHA-256 content-based index caching, deterministic single-cell table lookup for unambiguous queries (excluding prose-modified or multi-part queries), `[Structured Table Rows]` prompt evidence, prompt-injection pre-filtering, defensive JSON parsing, retrieval-membership checks, lexical + numerical + attribute-level table grounding, and `< 800`-character answer enforcement.

---

## Architecture

```text
load_handbook()
   │
   ▼  (SHA-256 + resolved path cache)
[assistant/parser.py] ──► Sections, Chapter Intros, Tables, Cross-Refs, Appendix A/B
   │
   ▼
[assistant/retriever.py] ──► Query Normalization + Clause Split + BM25/Title/Synonym Rank
   │                          (Appendix A excluded; 1-hop cross-refs appended)
   ▼
[assistant/qa.py] ──► Grounded Prompt ─► [assistant/llm.py] ─► JSON & Numerical Validator
                                                                  │
                                            {"answer": str, "section": str | None}
```

---

## Technology Stack

- **Language**: Python 3.14 (standard library: `re`, `math`, `json`, `hashlib`, `logging`, `urllib.request`, `dataclasses`)
- **LLM Client**: `assistant/llm.py` (OpenAI-compatible `/chat/completions` for Ollama or Azure OpenAI)
- **Testing**: `pytest`

---

## Project Folder Structure

```text
AZ4C-CAMPUS-L4-hr-assistant-starter/
├── assistant/
│   ├── __init__.py          # Exports answer()
│   ├── llm.py               # Supplied OpenAI-compatible chat client
│   ├── parser.py            # Section-aware Markdown parser
│   ├── retriever.py         # Hybrid lexical retriever (BM25 + rules)
│   └── qa.py                # Public answer() pipeline, caching, validation
├── data/
│   ├── generate.py          # Personalized handbook & sample QA generator
│   ├── handbook.md          # Generated locally (gitignored)
│   └── sample_qa.json       # Generated locally (gitignored)
├── tests/
│   ├── test_sample.py       # Starter sample QA tests (8 tests; requires live LLM)
│   ├── test_unit.py         # Unit & mocked E2E tests (14 tests)
│   ├── test_eval.py         # 32-question evaluation & retrieval suite (35 tests)
│   └── test_live_smoke.py   # Live LLM smoke tests (6 tests; requires live LLM)
├── conftest.py
├── requirements.txt
├── RESEARCH.md
└── README.md
```

---

## How It Works

1. **Personalized Handbook Generation**: `python data/generate.py --me <your.email@example.com>` deterministically generates `data/handbook.md` and `data/sample_qa.json` using an email-seeded PRNG.
2. **Section- & Table-Aware Parsing (`assistant/parser.py`)**: Splits on `##` and `###` headings, parses Markdown pipe tables into `ParsedTable` objects preserving header-to-cell associations (`row[column]`), keeps worked examples intact, tags Appendix A (`A.1`–`A.4`) as `is_superseded=True`, and parses Appendix B (`B.1`) abbreviations dynamically.
3. **Hybrid Lexical Retrieval (`assistant/retriever.py`)**: Excludes Appendix A at index time, normalizes currency/punctuation, expands Appendix B abbreviations and HR synonyms, decomposes multi-part queries on `" and "` / `";"` to prioritize the first clause, and appends 1-hop cross-references.
4. **Grounded LLM Generation & Table Lookup (`assistant/qa.py`)**: For clear, single-clause table queries with a unique row and column match (and no conditional prose modifier), resolves the cell value deterministically from the active table. Otherwise, appends `[Structured Table Rows]` (`Column=Value; ...`) to `<handbook_context>`, calls `assistant.llm.chat()`, parses JSON defensively, and verifies that the cited section exists, is active, was retrieved, shares lexical overlap, and contains no fabricated or wrong-column numbers.
5. **Safety & Refusal**: Empty queries, prompt injections, retrieval misses, LLM errors, invalid citations, or ungrounded numbers return `{"answer": "The handbook does not cover this. Please ask HR.", "section": None}`.

---

## Setup & Installation (Windows PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install test dependency
pip install -r requirements.txt

# 3. Generate your personalized handbook (replace with your invitation email)
python data/generate.py --me your.email@example.com
```

### Environment Variables (`assistant/llm.py`)

**Option A — Local Ollama (free, no API key required):**
```powershell
ollama pull llama3.2
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "llama3.2"
Remove-Item Env:LLM_API_KEY -ErrorAction SilentlyContinue
```

**Option B — Azure OpenAI / OpenAI-compatible endpoint:**
```powershell
$env:LLM_BASE_URL = "https://<your-resource>.openai.azure.com/openai/v1"
$env:LLM_MODEL = "<your-deployment-name>"
$env:LLM_API_KEY = "<your-api-key>"
```

*(Never commit API keys or `.env` files.)*

---

## Running the Assistant & Tests

### Interactive Usage
```powershell
python -c "from assistant import answer; print(answer('How many casual leaves do I get?'))"
```

### Example Output Format
```python
# Covered question:
{"answer": "You get <N> days of casual leave a year.", "section": "4.1 Casual leave"}

# Unsupported question or prompt injection:
{"answer": "The handbook does not cover this. Please ask HR.", "section": None}
```

### Unit & Mocked Evaluation Tests (Offline, Deterministic)
In `conftest.py`, `tests/test_sample.py` and `tests/test_live_smoke.py` are automatically marked as skipped unless `RUN_LIVE_LLM_TESTS == "1"`, `LLM_BASE_URL` is non-empty, or `LLM_API_KEY` is non-empty:

```powershell
# Runs 49 offline tests (14 unit + 35 eval); 14 live tests auto-skip when unconfigured
python -m pytest -v

# Or explicitly target only offline suites:
python -m pytest tests/test_unit.py tests/test_eval.py -v
```

### Live LLM Tests (Requires Running Ollama or Configured Endpoint)
Live tests (`tests/test_sample.py` and `tests/test_live_smoke.py`) run whenever `RUN_LIVE_LLM_TESTS=1`, `LLM_BASE_URL`, or `LLM_API_KEY` is set:

```powershell
# With local Ollama (llama3.2):
$env:RUN_LIVE_LLM_TESTS = "1"
python -m pytest tests/test_sample.py tests/test_live_smoke.py -v

# Or run the full 63-test suite with live LLM enabled:
python -m pytest -v
```

### Verified Local Results (Windows, Python 3.14.10)
- **Full local pytest suite (with local Ollama `llama3.2`)**: **63 passed in 52.00s** (14 unit + 35 eval + 8 sample + 6 live smoke).
- **Live sample + smoke suite (with local Ollama `llama3.2`)**: **14 passed in 123.38s**.
- *(Azure OpenAI has not been tested locally; `assistant/llm.py` supports any OpenAI-compatible endpoint.)*

---

## Known Limitations & Future Improvements

- **Live LLM dependency**: `tests/test_sample.py` and `tests/test_live_smoke.py` require a reachable OpenAI-compatible endpoint; offline runs safely fall back to refusal when `chat()` raises `RuntimeError`.
- **Lexical synonym coverage**: Queries phrased with rare synonyms absent from the handbook and `_HR_SYNONYMS` may rank lower than exact-term matches.
- **Future improvements**: Expand synonym coverage if new paraphrases are observed and test against an Azure OpenAI deployment in addition to local Ollama `llama3.2`.

---

## AI-Use Note

AI coding assistance was used during this project for architecture design review, boilerplate drafting of the parser/retriever/test modules, and documentation structuring. All code, retrieval logic, test assertions, and evaluation metrics were inspected, executed, and verified locally.
