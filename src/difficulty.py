"""
Difficulty scale and difficulty calibration against PDF questions.

Every PDF question gets a 1-10 difficulty score. A new question is shown to the
model together with PDF questions on the same topic ("anchors") and scored
RELATIVE to them. If the score falls outside the target level's range, the
generator gets "make it harder/easier" feedback. No anchors, no comparison.
"""
from llm_client import chat_json, LLMError
from retriever import get_pdf_anchors

# Level -> accepted score range (inclusive)
LEVEL_RANGES = {
    "Easy": (1, 3),
    "Medium": (4, 6),
    "Hard": (7, 10),
}

# Maximum number of anchor questions and their minimum similarity to the topic.
# The threshold keeps PDF questions from unrelated topics out of the comparison.
MAX_ANCHORS = 6
MIN_ANCHOR_SIMILARITY = 0.62

DIFFICULTY_RUBRIC = (
    "Difficulty scale (1-10):\n"
    "1-3 (Easy): single concept, direct formula application, 1-2 steps.\n"
    "4-6 (Medium): combines 2 concepts or needs a non-obvious setup, 3-5 steps.\n"
    "7-10 (Hard): multiple concepts, a key insight or proof-like reasoning, many steps "
    "or careful case analysis."
)


def normalize_level(level: str) -> str:
    level = (level or "").strip().lower()
    for name in LEVEL_RANGES:
        if name.lower() == level:
            return name
    return "Medium"


def score_to_level(score: int) -> str:
    for name, (low, high) in LEVEL_RANGES.items():
        if low <= score <= high:
            return name
    return "Hard" if score > 10 else "Easy"


def clamp_score(value) -> int | None:
    try:
        return max(1, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return None


def get_anchors(topic: str) -> list[dict]:
    """Scored PDF questions close enough to the topic, sorted easiest first."""
    anchors = get_pdf_anchors(topic, top_k=MAX_ANCHORS, min_similarity=MIN_ANCHOR_SIMILARITY)
    anchors = [a for a in anchors if a.get("difficulty_score") is not None]
    return sorted(anchors, key=lambda a: a["difficulty_score"])


def format_anchors(anchors: list[dict]) -> str:
    lines = []
    for i, a in enumerate(anchors, 1):
        lines.append(f"Reference {i} (difficulty {a['difficulty_score']}/10, {a['difficulty']}):\n"
                     f"{a['question']}")
    return "\n\n".join(lines)


def assess_difficulty(question: str, target_level: str, anchors: list[dict]) -> dict | None:
    """
    Scores the new question relative to the PDF anchors.
    Returns {'score', 'level', 'status' ('ok'|'too_easy'|'too_hard'), 'reason', 'feedback'},
    or None if there are no anchors or the model gives no usable answer.
    """
    if not anchors:
        return None

    target_level = normalize_level(target_level)
    low, high = LEVEL_RANGES[target_level]

    system_prompt = (
        "You are an experienced exam designer who calibrates question difficulty. "
        "You are given reference questions that already have difficulty scores, and one NEW question. "
        "Score the NEW question on the same 1-10 scale, judging it RELATIVE to the references "
        "(is it easier, similar, or harder than each one?).\n"
        f"{DIFFICULTY_RUBRIC}\n"
        "Respond ONLY with a JSON object with keys: "
        "'difficulty_score' (integer 1-10), 'reason' (short string comparing it to the references)."
    )
    user_prompt = (
        f"Reference questions:\n\n{format_anchors(anchors)}\n\n"
        f"NEW question:\n{question}"
    )

    try:
        data = chat_json(system_prompt, user_prompt, role="general", temperature=0.1,
                         required_keys=("difficulty_score",), purpose="difficulty")
    except LLMError as e:
        print(f" -> Difficulty check failed: {e}")
        return None

    score = clamp_score(data.get("difficulty_score"))
    if score is None:
        return None

    if score < low:
        status = "too_easy"
    elif score > high:
        status = "too_hard"
    else:
        status = "ok"

    reason = str(data.get("reason", "")).strip()
    feedback = None
    if status != "ok":
        direction = "HARDER" if status == "too_easy" else "EASIER"
        feedback = (
            f"Your previous attempt was rated {score}/10 relative to the reference questions, "
            f"but the target is {low}-{high}/10 ({target_level}). Make the new question {direction}. "
            f"Grader's note: {reason}"
        )

    return {"score": score, "level": score_to_level(score), "status": status,
            "reason": reason, "feedback": feedback,
            "target_range": (low, high)}
