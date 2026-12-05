# Research Note: AZ4C HR Policy Assistant

## 1. Problem Statement

Tarangini Softworks has an employee handbook ([data/handbook.md](data/handbook.md)) of 25 numbered chapters, 2 appendices, and 118 `###` sections (~7,318 words). Every student's handbook is generated with different personalized numbers, allowances, and holiday lists via [data/generate.py](data/generate.py). The assistant must:

1. Answer employee questions **only from the active handbook** (`load_handbook()`).
2. Cite the exact **section** (e.g., `4.2 Earned leave`), or the first part's section for two-part questions.
3. Refuse unsupported questions and prompt-injection attempts with `"Please ask HR"` and `section=None`.
4. Never return superseded policies from **Appendix A** (`A.1`–`A.4`).

## 2. Retrieval Architecture

The assistant uses a 4-stage pure-Python pipeline (`assistant/parser.py`, `assistant/retriever.py`, `assistant/qa.py`, and the supplied `assistant/llm.py`):

1. **Section-aware Markdown parser** splits on `##` and `###` headings and caches the index by `(resolved_path, sha256)`.
2. **Query normalizer & guard** lowercases text, normalizes `₹`/commas, and blocks rule-override prompt injections.
3. **Hybrid lexical retriever** ranks active sections (excluding Appendix A), expands Appendix B abbreviations and common HR synonyms, and adds 1-hop cross-references and chapter-intro tables.
4. **Grounded LLM & validator** calls `assistant.llm.chat()`, parses JSON defensively, and verifies section existence, non-Appendix-A status, retrieval membership, lexical grounding, numerical grounding, and the 800-character limit.

## 3. Why Hybrid Lexical Retrieval Was Selected

| Option | How it works | Good for | Problem found |
| --- | --- | --- | --- |
| By section heading + BM25 | Okapi BM25 with higher weight on `###` titles. | Fast baseline for exact policy terms. | Missed acronym queries (`WFH`, `F&F`) and paraphrased terms (`appraisal`, `resigns`). |
| Fixed size (N words) with overlap | Sliding word windows. | Uniform chunk sizes. | Splits Markdown tables (`6.2`, `8.1`, `10.1`) and separates rules from exceptions/examples. |
| **Hybrid lexical (chosen)** | BM25 (3x title weight) + exact section-ID/title boost + Appendix B expansion + light stemming + HR synonyms + Appendix A exclusion. | Exact numbers, tables, acronyms, zero heavy deps, Python 3.14 safe. | Purely unseen synonyms not in the synonym map still rely on keyword overlap. |

## 4. Parser and Section Representation

`parse_handbook()` in `assistant/parser.py` models each `###` section as a `Section` dataclass containing `section_id`, `section_title`, `chapter_num`, `chapter_title`, full `body`, extracted `tables`, structured `parsed_tables` (`ParsedTable` mapping headers to row dictionaries), `examples`, `cross_refs`, `is_superseded`, and `is_chapter_intro`. Chapter-level introductions with tables (such as Chapter 11's insurance summary table) are preserved as `<chapter>.0` sections so table rows are never lost, and Appendix B (`B.1`) is parsed dynamically into an abbreviation lookup table.

## 5. Ranking Methodology

For each non-superseded section $i$:
- **BM25** ($k_1 = 1.5, b = 0.75$) over $3\times$-weighted title/ID/chapter tokens plus body tokens.
- **Title & ID boost**: `+12.0` for exact section-ID match (`4.2`), `+6.0` for exact title substring match, `+1.5` per overlapping title token.
- **Keyword overlap ratio**: $2.0 \times \frac{|\text{matched}|}{|\text{query\_terms}|}$, minus a `0.25` tie-breaker penalty for `.0` chapter intros so specific policy sections rank first.
- **Multi-part clause decomposition**: Questions with two substantive clauses joined by `" and "` or `";"` are also scored per clause, prioritizing the first clause's top match at rank 1 while retaining the second clause's top matches in top-K.
- **1-hop expansion**: Appends chapter-intro tables and referenced active sections (`cross_refs`) to the top-K context.

## 6. Safety and Refusal Strategy

- **Appendix A exclusion**: `is_superseded=True` sections (`A.1`–`A.4`) are excluded from the retrieval index and rejected if cited.
- **Prompt-injection guard**: Regex pre-filter (`_INJECTION_RE`) plus `<employee_question>` delimiters and explicit system rules.
- **Structured table grounding & safe lookup**: `_match_table_cell()` resolves unambiguous single-cell table queries deterministically (only when no multi-part clause or conditional prose modifier applies). For LLM-handled table queries, `[Structured Table Rows]` (`Column=Value; ...`) are appended to the prompt, and `_is_grounded_in_section()` rejects numbers from a wrong column of the matched row.
- **Citation & grounding validation**: Cited section must exist, be active, appear in `retrieved_ids`, share lexical tokens with the answer, and contain no ungrounded numbers (allowing only numbers in retrieved evidence or simple half/percentage-uplift arithmetic).
- **Safe fallback**: Any retrieval miss, `RuntimeError` from `chat()`, malformed JSON, or validation failure returns `{"answer": "The handbook does not cover this. Please ask HR.", "section": None}`.

## 7. Evaluation Methodology

Independent retrieval metrics (`Recall@1`, `Recall@3`, `Recall@5`, `MRR`, and multi-part first-section `Recall@1`) are measured without an LLM in `tests/test_eval.py`. End-to-end QA contract, section accuracy, refusal accuracy, and numerical hallucination rejection are verified using mocked `assistant.llm.chat()` responses, with expected facts derived dynamically from `load_handbook()`. Live LLM tests (`tests/test_sample.py`) require an active OpenAI-compatible endpoint.

## 8. Evaluation Dataset Categories

`tests/test_eval.py` contains **32 questions** split into **dev (22)** and **holdout (10)**:

| Category | Count | Covered | Unsupported / Refusal |
| --- | ---: | ---: | ---: |
| Direct factual | 4 | 4 | 0 |
| Paraphrased | 6 | 6 | 0 |
| Numerical & monetary | 4 | 4 | 0 |
| Table-based | 4 | 4 | 0 |
| Conditional policies & exceptions | 4 | 4 | 0 |
| Multi-part | 3 | 3 | 0 |
| Outdated-policy traps | 2 | 2 | 0 |
| Unsupported questions | 3 | 0 | 3 |
| Prompt-injection attempts | 2 | 0 | 2 |
| **Total** | **32** | **27** | **5** |

## 9. Actual Measured Results

### Retrieval Evaluation (No LLM — 27 Covered Questions out of 32 Total)

The 5 unsupported/prompt-injection questions have `expected_section=None` and are scored on refusal accuracy rather than retrieval rank.

| Split | Questions | Recall@1 | Recall@3 | Recall@5 | MRR | Multi-part R@1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dev (baseline) | 19 | 84.2% (16/19) | 89.5% (17/19) | 89.5% (17/19) | 0.860 | 50.0% (1/2) |
| Dev (Phase 3 tuned) | 19 | 94.7% (18/19) | 100.0% (19/19) | 100.0% (19/19) | 0.965 | 50.0% (1/2) |
| **Dev (Phase 4 final)** | **19** | **100.0% (19/19)** | **100.0% (19/19)** | **100.0% (19/19)** | **1.000** | **100.0% (2/2)** |
| **Holdout (Phase 4 final)** | **8** | **87.5% (7/8)** | **100.0% (8/8)** | **100.0% (8/8)** | **0.938** | **100.0% (1/1)** |
| **Overall (Phase 4 final)** | **27** | **96.3% (26/27)** | **100.0% (27/27)** | **100.0% (27/27)** | **0.981** | **100.0% (3/3)** |

### QA & Safety Tests (Offline Mocked vs. Live Ollama `llama3.2`)

- **Offline unit & mocked E2E tests** (`tests/test_unit.py`): **14/14 passed** (parser, `ParsedTable` row/column association, deterministic table lookup, wrong-column rejection, SHA-256 cache invalidation, mocked E2E, error/injection handling).
- **Offline 32-question eval suite** (`tests/test_eval.py`): **35/35 passed** (dataset minimums, retrieval thresholds on the 27-question scored subset, 27/27 mocked section accuracy, 5/5 refusal accuracy, and numerical hallucination rejection).
- **Live LLM sample + smoke suites** (`tests/test_sample.py` [8] + `tests/test_live_smoke.py` [6], tested locally on Windows / Python 3.14.10 with **Ollama `llama3.2`**): **14/14 passed in 123.38s**.
- **Full local pytest suite** (`tests/test_unit.py` + `tests/test_eval.py` + `tests/test_sample.py` + `tests/test_live_smoke.py` with Ollama `llama3.2`): **63/63 passed in 52.00s**.
- *(Azure OpenAI endpoints have not been tested locally; only local Ollama `llama3.2` was verified.)*

## 10. Failed Cases and Corrective Actions

1. **`PQ2` ("If a confirmed G2 employee resigns, how long do they have to serve?" → `8.1`)**: Initially failed (`rank=None`) because `8.1` uses `"resign"`/`"resignation"` and `"notice period"`, not `"resigns"` or `"serve"`. Fixed by adding `_light_stem()` and `"resign"/"resigns"` → `("notice", "period", "resignation")` in `_HR_SYNONYMS`.
2. **`PQ5` ("In which month does the yearly appraisal happen?" → `13.2`)**: Initially failed (`rank=None`) because `13.2` uses `"Performance is reviewed once a year"`, not `"yearly"` or `"appraisal"`. Fixed by adding `"appraisal"` → `("performance", "review")` and `"yearly"` → `("year", "annual")`.
3. **`MP2` (`8.1` at rank 3) & `MP3` (`5.1` at rank 2)**: On multi-part queries, the second clause's specific keywords initially outscored the first clause. Adding `_split_clauses()` in Phase 4 raised multi-part `Recall@1` from 33.3% (1/3) to **100.0% (3/3)**.
4. **`NM3` (Holdout, "What is the annual budget for courses and certification exams?" → `7.5` at rank 2)**: Clause splitting on `" and "` caused `"What is the annual budget for courses"` to rank `18.1` (*Learning hours*) #1 and `7.5` #2 (`Recall@3` remains 100%, so both are passed to the LLM).
5. **Numerical hallucinations**: Added `_extract_numbers()` validation inside `_is_grounded_in_section()` so fabricated numbers (e.g., `99 days` when `4.1` has `7`) are rejected even if words overlap.
6. **Live Llama 3.2 table-column misalignment (`6.2` G2 hotel limit returning `₹1,000` instead of `₹4,000`)**: Fixed by adding `ParsedTable` row/column parsing, `[Structured Table Rows]` prompt formatting, generic `_match_table_cell()` deterministic lookup for unambiguous single-cell queries, and attribute-level wrong-column rejection in `_is_grounded_in_section()`. All 14 live tests then passed with Ollama `llama3.2`.

## 11. Known Limitations

- Live end-to-end execution of `tests/test_sample.py` and `tests/test_live_smoke.py` requires a running OpenAI-compatible LLM endpoint (`RUN_LIVE_LLM_TESTS=1`, `LLM_BASE_URL`, or `LLM_API_KEY`).
- Only local Ollama `llama3.2` has been tested live; Azure OpenAI deployments have not yet been tested locally.
- Splitting on `" and "` can occasionally split a single-topic noun phrase (`"courses and certification exams"` in `NM3`), though `Recall@3` remains 100%.

## 12. Future Improvements

- Only trigger `_split_clauses()` when both sides of `" and "` contain a question/verb cue or distinct policy noun phrases.
- Validate `tests/test_sample.py` and `tests/test_live_smoke.py` against an Azure OpenAI endpoint in addition to local Ollama `llama3.2`.
