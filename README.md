# Local RAG Question Generator with Verification

A Python project that generates new university-level maths questions (with step-by-step solutions) using a **local LLM**, a **vector database** of example questions, a **difficulty check** against real course questions, and a **verification step** that recomputes the answer with Python.

It runs fully offline on a MacBook Air (M2, 8 GB RAM) with [Ollama](https://ollama.com), and can switch to a larger hosted model through an OpenAI-compatible API (Groq) by changing one setting.

> **Status:** work in progress. See [Limitations](#limitations) for what does not work well yet.

---

## How it works

```
  example questions (JSON)        course PDFs (your own, not in this repo)
            │                                  │
            ▼                                  ▼
      ┌───────────┐                    ┌───────────────┐  split into questions,
      │ ingest.py │                    │ pdf_reader.py │  LLM gives topic + difficulty 1-10
      └───────────┘                    └───────────────┘
            │      embed (nomic-embed-text)    │
            └──────────────┬───────────────────┘
                           ▼
                   ┌──────────────┐
                   │   ChromaDB   │  questions + vectors + metadata
                   └──────────────┘
                           │
   user: topic + level     │  similar examples (cosine similarity)
            │              │  + PDF "anchor" questions of known difficulty
            ▼              ▼
      ┌─────────────────────────┐
      │ generator.py            │  new question + solution (JSON)
      │  └ copy check (word     │  too much shared wording? → regenerate
      │    trigram overlap)     │
      └─────────────────────────┘
                   │
                   ▼
      ┌─────────────────────────┐
      │ difficulty.py           │  score vs. anchors off target?
      │                         │  → regenerate with "harder/easier" feedback
      └─────────────────────────┘
                   │
                   ▼
      ┌─────────────────────────┐  1) LLM writes Python → run in a separate process
      │ verifier.py             │  2) final answer compared with the Python result in code
      │                         │  3) LLM critic reviews the solution
      └─────────────────────────┘
                   │
          valid → saved back to ChromaDB (so later copy checks include it)
          invalid → regenerate (up to 3 rounds)
```

### 1. Storing questions (`ingest.py`, `retriever.py`)
Each question is turned into an **embedding**: a 768-dimensional vector from the `nomic-embed-text` model, so that questions with similar meaning point in similar directions. Stored texts and search texts get the prefixes `search_document:` / `search_query:`, which this embedding model expects. Vectors, text and metadata (topic, difficulty, source) are kept in a local **ChromaDB** collection.

Search uses **cosine similarity**:

$$\text{sim}(q, d) = \frac{q \cdot d}{\lVert q \rVert \, \lVert d \rVert}$$

ChromaDB returns cosine *distance* ($1 - \text{sim}$), which the code converts back.

### 2. Reading course PDFs (`pdf_reader.py`)
1. Text is extracted page by page with `pypdf`.
2. It is split into questions using their numbering (`1.`, `2a)`, `Question 4`, `Soru 3` ...). A regular expression plus rules such as "the next question number must follow the previous one" filter out false matches like `3.` inside a sentence. Text after `Solution:` is stored separately. If no numbering is found, the LLM extracts the questions.
3. The LLM labels each question with a topic and a **difficulty score from 1 to 10** using a written rubric (several questions per request to save API calls).
4. Each question gets an id from a hash of its text, so reading the same PDF twice adds nothing new.

### 3. Generation and copy check (`generator.py`)
The closest stored questions are placed in the prompt as **few-shot examples** (the *retrieval-augmented generation*, or RAG, part). The model answers in JSON with `question`, `step_by_step_solution` and `final_answer`.

**Copy check:** the new question is compared with every stored question by **word-trigram overlap** (Jaccard similarity of 3-word sequences, numbers included). Embeddings turned out to be unsuitable here: course questions share so much boilerplate ("Let X be a random variable with density ...") that unrelated questions had a median cosine similarity of about 0.95. On my course PDFs, trigram overlap separated them clearly: distinct questions had a median of 0.25 (95% below 0.55), while a copy with only the numbers changed scored 0.85. The threshold is 0.50.

### 4. Difficulty calibration (`difficulty.py`)
If PDF questions on the same topic exist, up to 6 of them (with their 1-10 scores) are used as **anchors**. The generator sees them as examples of the target level, and afterwards a separate LLM call scores the new question *relative to the anchors*. If the score is outside the target range (Easy 1-3, Medium 4-6, Hard 7-10), the question is regenerated with feedback such as "make it harder".

### 5. Verification (`verifier.py`)
LLMs often make arithmetic mistakes, so the answer is checked in three ways:

1. **Python recomputation:** the model writes a short script that computes the answer. It runs in a **separate process with a 10-second time limit** (so an infinite loop cannot freeze the program), with only a few maths modules allowed. If the code fails, the model gets the error message and one more try.
2. **Comparison in code:** both the proposed final answer and the Python result are parsed into numbers (fractions, `sqrt`, `π`, LaTeX like `\frac{1}{4}`, percentages) and compared with a tolerance that accounts for rounding.
3. **LLM critic:** a second call reviews the solution.

A question is valid only if the critic approves **and** the numbers do not contradict each other. If the Python check fails entirely, the question is rejected instead of trusting the critic alone.

### 6. LLM client (`llm_client.py`)
All model calls go through `chat_json(...)`. One environment variable chooses the backend:

| `LLM_PROVIDER` | Backend | Models |
|---|---|---|
| `local` | Ollama on the laptop | `qwen2.5:3b` (text), `qwen2.5-coder:3b` (code) |
| `groq` | Groq API (OpenAI-compatible) | `openai/gpt-oss-120b` |

It also retries when the model returns broken JSON, repairs LaTeX backslashes that break JSON parsing (e.g. `\frac` read as a form-feed character + `rac`), stops cleanly when the Groq daily limit is reached, and counts requests per step.

---

## Example

A real run with `LLM_PROVIDER=groq` (`openai/gpt-oss-120b`), topic *Conditional Probability*, level *Medium*. The step-by-step solution is shortened here.

```
Found 6 reference questions from PDFs on this topic (scores: 4, 5, 5, 5, 5, 7).
Difficulty will be calibrated against them.

--- Generating (round 1/3) ---
 -> Highest wording overlap with stored questions: 0.1224

=== GENERATED QUESTION ===
Let X be an exponentially distributed random variable with unknown rate λ>0.
It is known that P(X>15 | X>5) = 0.2. Using this information, compute the
conditional probability P(X>7 | X<12).

=== STEP-BY-STEP SOLUTION ===  (shortened)
1. Memoryless property: P(X>15 | X>5) = P(X>10) = e^(-10λ) = 0.2
2. Let r = e^(-λ) = 0.2^(1/10)
3. P(X>7 | X<12) = P(7<X<12) / P(X<12) = (r^7 - r^12) / (1 - r^12)

=== FINAL ANSWER ===
(0.2^{0.7}-0.2^{1.2})/(1-0.2^{1.2}) \approx 0.2095

=== DIFFICULTY CHECK (vs. PDF questions) ===
Score: 6/10 (Medium) | Target: 4-6/10 -> ON TARGET
Reason: Slightly harder than the medium references because it requires solving
for the exponential rate from a given conditional probability first.

=== VERIFICATION REPORT ===
Python code used:
  lam = -math.log(0.2) / 10
  num = math.exp(-lam * 7) - math.exp(-lam * 12)
  den = 1 - math.exp(-lam * 12)
  ans = num / den
Valid?              : True
  Critic verdict    : True
  Matches Python    : True
Python result       : 0.20955105527630696

Question verified and saved to the database (id: gen_cd0f478f33c7).
Model requests this run: 4 (generation: 1, difficulty: 1, verify_code: 1, verify_critic: 1)
```

Note that "Matches Python" was decided in code, not by the model: the LaTeX-style final answer was parsed into a number and compared with the Python result.

---

## Setup

Requirements: Python 3.10+, [Ollama](https://ollama.com).

```bash
# 1. models
ollama pull qwen2.5:3b
ollama pull qwen2.5-coder:3b
ollama pull nomic-embed-text

# 2. environment
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. configuration: create a file named .env in the project root
#    LLM_PROVIDER=local          # or groq
#    GROQ_API_KEY=your_key_here  # only needed for groq

# 4. run from the project root (not from inside src/)
python src/ingest.py                      # store the example questions
python src/pdf_reader.py path/to/file.pdf # optional: add questions from your own PDFs
python src/main.py                        # generate a question
```

Course PDFs are not included in this repository; put your own in `data/pdfs/` (ignored by git).

## Project structure

```
local-question-generator/
├── data/
│   └── sample_questions.json   # a few example questions (probability, linear algebra)
├── src/
│   ├── main.py                 # command-line menu: generate a question / read a PDF
│   ├── ingest.py               # store the example questions
│   ├── pdf_reader.py           # split PDFs into questions, score topic and difficulty
│   ├── retriever.py            # ChromaDB access, embeddings, similarity, copy check
│   ├── generator.py            # few-shot generation with retries
│   ├── difficulty.py           # difficulty scale and calibration against PDF anchors
│   ├── verifier.py             # Python recomputation, answer comparison, LLM critic
│   └── llm_client.py           # one interface for Ollama / Groq, JSON repair, usage count
├── requirements.txt
└── README.md
```

---

## Limitations

- **Difficulty scores come from an LLM.** Both the PDF scores and the comparison are model judgements; I have not checked them against human ratings.
- **Answers that are not a single number cannot be compared in code.** For eigenvectors, sets or proofs the numeric check returns "could not compare", and validity then depends on the LLM critic alone.
- **The Python environment is not a real sandbox.** Restricted built-ins and a separate process prevent accidents, but this can be escaped. It is meant for local use, not for running untrusted code.
- **The copy-check threshold was measured on one course's PDFs.** Other subjects may need a different value. The anchor similarity cut-off (0.62) has not been tested systematically.
- **Small local models are weak at maths.** The 3B models make arithmetic and logic errors more often; the hosted 120B model is better but needs an API key and has a daily request limit.
- **PDF splitting depends on numbering.** Unusual layouts, scanned PDFs (no OCR) and questions spread across complex formatting can be split incorrectly.

## Next steps

- [ ] Build a small labelled test set and measure how often the verifier's verdict is correct
- [ ] Compare local and hosted models on that test set
- [ ] Check LLM difficulty scores against my own ratings
- [ ] Let the model output parameters and use fixed Python functions for common question types, instead of running model-written code
