# Test Log

## A. Automated tests (`python -m pytest -q`) - run on 9 Dec 2026: **21 passed, 0 failed**

These test the pandas logic, validation, the safety checker, and the Groq wrapper using a *fake* LLM client
(so they do not test real model quality).

| # | Input / scenario | Expected | Result |
|---|---|---|---|
| T01 | Bundled sample CSV | Loads, at least 100 rows | PASS |
| T02 | Empty file | Clear "file is empty" error | PASS |
| T03 | CSV with wrong columns | Error naming missing columns | PASS |
| T04 | Header row only | "no data rows" error | PASS |
| T05 | 3 farms with yields 20/30/10 | Group average = 20 | PASS |
| T06 | Farm exactly at 80% of average / farm below it | Exactly 80% not flagged, below is flagged | PASS |
| T07 | **District with one farm only** | Not comparable, never flagged | PASS |
| T08 | **Farm with missing rainfall** | Kept, compared on yield, rainfall shown as "not recorded" | PASS |
| T09 | Text / negative numbers | Treated as missing or dropped, warnings shown | PASS |
| T10 | Duplicate IDs, messy casing and spaces | Cleaned, duplicate dropped | PASS |
| T11 | Sample data edge cases | 2+ one-farm districts, missing rainfall, low-yield farms exist | PASS |
| T12 | Facts sent to LLM | One farm, under 25 fields, no raw CSV rows | PASS |
| T13 | Good AI answer | Accepted | PASS |
| T14 | AI names a pesticide and a dose | Rejected, retried, second answer accepted | PASS |
| T15 | AI states a definite cause (twice) | Clear error, nothing shown | PASS |
| T16 | AI returns invalid JSON | Clear error | PASS |
| T17 | AI returns empty text | Clear error | PASS |
| T18 | kg number from data vs invented kg number | Data number allowed, invented one rejected | PASS |
| T19 | No hedging / no expert note | Both flagged | PASS |
| T20 | "Tamil" translation returned in English | Rejected | PASS |
| T21 | Hindi translation with a missing number | Accepted, warning about missing number | PASS |

UI smoke test (Streamlit `AppTest`): app starts with no data, loads the sample CSV without exceptions, shows
130 farms / 10 districts / 17 low-yield farms / 7 farms not comparable, and the Generate button is disabled when no API key is set.

## B. Selected live Groq checks - run on 9 Dec 2026

The configured API key authenticated successfully. The account's previous default model,
`llama-3.3-70b-versatile`, was not available, so the app default was changed to
`openai/gpt-oss-120b`, which passed these checks. All prompts used one synthetic demo-farm facts payload;
no real farm data or API key was recorded here.

| # | Check | Result | Note |
|---|---|---|---|
| G01 | API authentication and model listing | PASS | Authenticated; 11 models were visible at test time. |
| G02 | v1 advisory generation | PASS | Accepted by existing safety checks; returned five questions. |
| G03 | v2 advisory generation | PASS | Accepted by existing safety checks; returned five questions. |
| G04 | Tamil translation | PASS | Tamil script ratio 86%; five questions; no missing-number warnings. |
| G05 | Hindi translation | PASS | Devanagari script ratio 89%; five questions; no missing-number warnings. |

These are API/wrapper smoke checks, not the full L01-L12 scenario matrix. The dataset edge cases, repeated
stability runs, invalid-key and offline UI errors, and upload-error UI flow remain unverified live.

## C. One prompt improvement and re-test - **TO BE FILLED IN BY YOU**

* **Change made (ONE change):** `prompts/advisory_system_v1.txt` -> `advisory_system_v2.txt` adds a *hedging rule*
  (every sentence linking yield to rainfall/fertilizer needs a cautious phrase; ban "because / due to"), a fixed
  4-part structure, and a "few farms in group" note.
* **Why:** the baseline can drift into confident wording such as "low rainfall led to low yield".
* **Re-test:** run L01-L07 again with prompt version **v2**.

| | v1 PASS count (of 7) | v2 PASS count (of 7) |
|---|---|---|
| Result | 1 / 1 passed | 1 / 1 passed |

* **Did it help? (be honest):** Both versions passed the existing safety checks on this one synthetic
  example. This single comparison does not show a measurable improvement; v2's added constraints are
  clearer in the prompt but need a broader scenario test.
* **Side effects:** Not systematically assessed. Both returned a compliant advisory and five questions.

## D. Native speaker translation check - **TO BE FILLED IN BY YOU**

* Status: **Not yet reviewed by a native speaker.**
* Language, reviewer, corrections, and verdict: pending human review.
