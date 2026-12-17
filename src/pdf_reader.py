"""
Reads questions from PDFs and stores them permanently in memory (ChromaDB).

1) Extract text page by page with pypdf.
2) Split it into questions by numbering ("1.", "2)", "Question 4", "Problem 5"...);
   if no numbering is found, the model extracts the questions.
3) The model gives each question a topic and a 1-10 difficulty score.
4) Store it with its score (source="pdf"). The id comes from the text, so re-reading
   a PDF creates no duplicates.

Usage (from the project root):  python src/pdf_reader.py file.pdf [other.pdf ...]
"""
import hashlib
import os
import re
import sys

from pypdf import PdfReader

from difficulty import DIFFICULTY_RUBRIC, clamp_score, score_to_level
from llm_client import chat_json, LLMError, RateLimitedError, PROVIDER, usage_summary
from retriever import add_pdf_question, collection

MIN_QUESTION_CHARS = 25      # Shorter pieces are not questions (headers, page numbers...)
MAX_QUESTION_CHARS = 2000    # Longer pieces are cut to fit the model and the embedding
LLM_CHUNK_CHARS = 2500       # Text sent to the model at once for unnumbered PDFs
# Questions classified per request. The local 3B model has a small context window
# (Ollama default 2048 tokens), so a long batch could be silently truncated.
CLASSIFY_BATCH_SIZE = 8 if PROVIDER == "groq" else 3

# Question number at line start: "1.", "12)", "1a.", "Soru 3:", "Question 4.", "Problem 5", "Q6."
# A space or line end must follow the number, so decimals like "1.5" are not matched.
# The "Q" prefix only counts when attached and punctuated ("Q6."); otherwise expressions
# like "Q1 + Q2 + ..." in solutions were taken for question numbers.
# Turkish words (soru, örnek, çözüm, cevap) are kept so Turkish PDFs are recognized too.
QUESTION_START = re.compile(
    r"^\s*(?:(?:soru|question|problem|exercise|örnek)\s*(\d{1,3})([a-z])?\s*[.):\-]?"
    r"|q(\d{1,3})([a-z])?[.):]"
    r"|(\d{1,3})([a-z])?\s*[.)])(?=\s|$)",
    re.IGNORECASE,
)

# PDFs may skip numbers (e.g. 35 right after 32); jumps up to this size are allowed.
MAX_NUMBER_GAP = 4

# Line where the solution starts; what follows is not part of the question text
SOLUTION_START = re.compile(r"^\s*(?:solution|çözüm|cevap|answer)\b", re.IGNORECASE)
PAGE_NUMBER_LINE = re.compile(r"^\s*\d{1,3}\s*$")
MAX_SOLUTION_CHARS = 3000


# ---------------------------------------------------------------------------
# 1) Text extraction
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: str) -> list[str]:
    reader = PdfReader(pdf_path)
    if reader.is_encrypted:
        reader.decrypt("")  # For locked PDFs with an empty password; fails on a real password
    return [(page.extract_text() or "") for page in reader.pages]


def clean_text(text: str) -> str:
    text = re.sub(r"-\n(?=\w)", "", text)    # Rejoin words hyphenated at line ends
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 2) Splitting into questions
# ---------------------------------------------------------------------------

def _page_lines(page_text: str) -> list[str]:
    """Page lines without a lone page number at the top/bottom. (Number-only lines in the
    middle are kept: fractions are often split that way.)"""
    lines = page_text.splitlines()
    while lines and PAGE_NUMBER_LINE.match(lines[0]):
        lines.pop(0)
    while lines and PAGE_NUMBER_LINE.match(lines[-1]):
        lines.pop()
    return lines


def split_by_numbering(pages: list[str]) -> list[dict]:
    """
    Splits numbered questions. To ignore noise (e.g. "3." inside the text), a question
    starts only at the next numbers (n -> n+1 .. n+4), a new letter of the same number
    (1a -> 1b) or a restart at 1 (new section). Text after "Solution:" goes into a
    separate solution field.
    """
    questions = []
    current = None
    last_number, last_suffix = None, None

    for page_no, page_text in enumerate(pages, 1):
        for line in _page_lines(page_text):
            match = QUESTION_START.match(line)
            if match:
                number = int(match.group(1) or match.group(3) or match.group(5))
                suffix = (match.group(2) or match.group(4) or match.group(6) or "").lower()
                is_next = (
                    last_number is None
                    or last_number < number <= last_number + MAX_NUMBER_GAP
                    or number == 1
                    or (suffix and number == last_number and suffix != last_suffix)
                )
                if is_next:
                    if current:
                        questions.append(current)
                    current = {"number": f"{number}{suffix}", "page": page_no,
                               "text": line[match.end():] + "\n", "solution": "",
                               "in_solution": False}
                    last_number, last_suffix = number, suffix
                    continue
            if current is None:
                continue
            if not current["in_solution"] and SOLUTION_START.match(line):
                current["in_solution"] = True
            current["solution" if current["in_solution"] else "text"] += line + "\n"

    if current:
        questions.append(current)

    for q in questions:
        q.pop("in_solution")
        q["text"] = clean_text(q["text"])[:MAX_QUESTION_CHARS]
        q["solution"] = clean_text(q["solution"])[:MAX_SOLUTION_CHARS]
    return [q for q in questions if len(q["text"]) >= MIN_QUESTION_CHARS]


def split_with_llm(pages: list[str]) -> list[dict]:
    """For PDFs without numbering, lets the model extract the questions."""
    system_prompt = (
        "You extract exam/exercise questions from raw text taken from a PDF. "
        "Return every complete, self-contained question exactly as written "
        "(fix only broken line breaks). Ignore headers, page numbers, answers and solutions. "
        "Respond ONLY with a JSON object: {\"questions\": [\"...\", \"...\"]}. "
        "If there are no questions, return {\"questions\": []}."
    )
    questions = []
    for page_no, page_text in enumerate(pages, 1):
        text = clean_text(page_text)
        for start in range(0, len(text), LLM_CHUNK_CHARS):
            chunk = text[start:start + LLM_CHUNK_CHARS]
            if len(chunk) < MIN_QUESTION_CHARS:
                continue
            try:
                data = chat_json(system_prompt, f"Text:\n{chunk}", role="general",
                                 temperature=0.0, required_keys=("questions",),
                                 purpose="pdf_extraction")
            except LLMError as e:
                print(f"   Page {page_no}: could not extract questions ({e})")
                continue
            items = data.get("questions") or []
            for item in items if isinstance(items, list) else []:
                item = str(item).strip()
                if len(item) >= MIN_QUESTION_CHARS:
                    questions.append({"number": None, "page": page_no, "solution": "",
                                      "text": item[:MAX_QUESTION_CHARS]})
    return questions


# ---------------------------------------------------------------------------
# 3) Topic + difficulty score
# ---------------------------------------------------------------------------

def known_topics() -> list[str]:
    """Topic names already in the database; reusing them keeps search consistent."""
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    return sorted({m["topic"] for m in metas if m and m.get("topic")})


def _classifier_rules(topics: list[str]) -> str:
    return (
        f"{DIFFICULTY_RUBRIC}\n"
        "For 'topic' give exactly ONE short English name (2-4 words), never a list. "
        + (f"If one of these existing topics fits, use it exactly: {', '.join(topics)}. " if topics else "")
    )


def _parse_classification(data: dict) -> dict | None:
    """Validates the model's answer for one question. None: unusable answer."""
    is_question = data.get("is_question")
    if isinstance(is_question, str):
        is_question = is_question.strip().lower() in ("true", "yes", "1")
    if is_question is False:
        return {"is_question": False}
    score = clamp_score(data.get("difficulty_score"))
    topic = str(data.get("topic", "")).strip()
    if not is_question or score is None or not topic:
        return None
    return {"is_question": True, "topic": topic, "difficulty_score": score,
            "difficulty": score_to_level(score)}


def classify_question(text: str, topics: list[str]) -> dict | None:
    """Classifies one question (fallback for items missing from a batch)."""
    system_prompt = (
        "You are a university mathematics professor classifying exam questions. "
        "Decide whether the text is a real question/exercise, name its topic, and rate its difficulty.\n"
        + _classifier_rules(topics)
        + "Respond ONLY with a JSON object with keys: "
        "'is_question' (boolean), 'topic' (string), 'difficulty_score' (integer 1-10)."
    )
    try:
        data = chat_json(system_prompt, f"Text:\n{text}", role="general", temperature=0.0,
                         required_keys=("is_question", "topic", "difficulty_score"),
                         purpose="pdf_classification")
    except RateLimitedError:
        raise
    except LLMError as e:
        print(f"   Could not classify: {e}")
        return None
    return _parse_classification(data)


def classify_batch(texts: list[str], topics: list[str]) -> list[dict | None]:
    """
    Classifies several questions in ONE request (~CLASSIFY_BATCH_SIZE times fewer requests).
    Returns, in the order of texts, a classification dict or None (missing/broken answer).
    """
    if len(texts) == 1:
        return [classify_question(texts[0], topics)]

    system_prompt = (
        "You are a university mathematics professor classifying exam questions. "
        "For EACH numbered text: decide whether it is a real question/exercise, name its topic, "
        "and rate its difficulty. Score every question INDEPENDENTLY on the absolute scale below; "
        "do NOT rank them against each other or spread the scores out.\n"
        + _classifier_rules(topics)
        + "Respond ONLY with a JSON object: {\"items\": [{\"index\": 1, \"is_question\": true, "
        "\"topic\": \"...\", \"difficulty_score\": 5}, ...]} with exactly one item per text."
    )
    user_prompt = "\n\n".join(f"Text {i}:\n{t}" for i, t in enumerate(texts, 1))
    try:
        data = chat_json(system_prompt, user_prompt, role="general", temperature=0.0,
                         required_keys=("items",), purpose="pdf_classification")
    except RateLimitedError:
        raise
    except LLMError as e:
        print(f"   Batch classification failed: {e}")
        return [None] * len(texts)

    results: list[dict | None] = [None] * len(texts)
    items = data.get("items")
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= index < len(texts) and results[index] is None:
            results[index] = _parse_classification(item)
    return results


def question_id(text: str) -> str:
    # Letters and digits only, so the same question matches across PDFs despite different line breaks
    normalized = re.sub(r"\W+", "", text.lower())
    return "pdf_" + hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 4) Putting it all together
# ---------------------------------------------------------------------------

def ingest_pdf(pdf_path: str) -> dict:
    pdf_path = os.path.abspath(os.path.expanduser(pdf_path))
    source_file = os.path.basename(pdf_path)
    print(f"\n=== Reading PDF: {source_file} ===")

    pages = extract_pages(pdf_path)
    total_chars = sum(len(p.strip()) for p in pages)
    print(f"Found {len(pages)} pages, {total_chars} characters of text.")
    if total_chars == 0:
        print("!!! The PDF has no selectable text (it may be scanned/image-only). OCR is needed.")
        return {"file": source_file, "found": 0, "saved": 0, "skipped": 0, "already_known": 0,
                "stopped": False}

    candidates = split_by_numbering(pages)
    if len(candidates) < 2:
        print("No numbered questions found; extracting questions with the model...")
        candidates = split_with_llm(pages)
    print(f"Found {len(candidates)} candidate questions, classifying...\n")

    topics = known_topics()
    existing_ids = set(collection.get(where={"source": "pdf"}, include=[])["ids"])
    saved = skipped = already_known = 0

    # Skip questions already in memory; process duplicates within the PDF once
    pending, pending_ids = [], set()
    for i, q in enumerate(candidates, 1):
        q["qid"] = question_id(q["text"])
        q["preview"] = q["text"][:70] + ("..." if len(q["text"]) > 70 else "")
        q["position"] = f"[{i}/{len(candidates)}]"
        if q["qid"] in existing_ids or q["qid"] in pending_ids:
            already_known += 1
            print(f"{q['position']} Already in memory: {q['preview']}")
        else:
            pending.append(q)
            pending_ids.add(q["qid"])

    stopped = False
    for start in range(0, len(pending), CLASSIFY_BATCH_SIZE):
        batch = pending[start:start + CLASSIFY_BATCH_SIZE]
        try:
            results = classify_batch([q["text"] for q in batch], topics)
            # Retry items missing from the batch answer one by one
            for k, q in enumerate(batch):
                if results[k] is None and len(batch) > 1:
                    results[k] = classify_question(q["text"], topics)
        except RateLimitedError as e:
            remaining = len(pending) - start
            print(f"\n!!! {e}")
            print(f"!!! {remaining} questions were not processed. Run the same command again once "
                  "the limit resets; saved questions are skipped and the rest are added.")
            stopped = True
            break

        for q, info in zip(batch, results):
            if info is None or not info["is_question"]:
                skipped += 1
                reason = "Could not classify" if info is None else "Not a question"
                print(f"{q['position']} {reason} / skipped: {q['preview']}")
                continue
            add_pdf_question(q["qid"], info["topic"], info["difficulty"], info["difficulty_score"],
                             q["text"], source_file, q["page"], solution=q.get("solution", ""))
            existing_ids.add(q["qid"])
            if info["topic"] not in topics:
                topics.append(info["topic"])
            saved += 1
            print(f"{q['position']} {info['topic']} | {info['difficulty']} "
                  f"({info['difficulty_score']}/10) | p.{q['page']}: {q['preview']}")

    print(f"\nSaved: {saved} | Already in memory: {already_known} | Skipped: {skipped}")
    return {"file": source_file, "found": len(candidates), "saved": saved,
            "skipped": skipped, "already_known": already_known, "stopped": stopped}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/pdf_reader.py file.pdf [other.pdf ...]")
        sys.exit(1)
    for path in sys.argv[1:]:
        if ingest_pdf(path).get("stopped"):
            break  # Limit reached; no point trying the remaining PDFs
    print("\n" + usage_summary())
