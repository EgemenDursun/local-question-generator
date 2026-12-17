from retriever import retrieve_similar_questions, find_most_overlapping_question, format_for_embedding
from llm_client import chat_json, LLMError
from difficulty import LEVEL_RANGES, DIFFICULTY_RUBRIC, normalize_level, format_anchors

# A question counts as a copy when its word-trigram overlap (0-1) reaches this value.
# Measured on the course PDFs: 95% of distinct questions are below 0.55 (median 0.25);
# a number-swapped copy scores 0.85, a 2a/2b pair on the same scenario 0.67.
OVERLAP_THRESHOLD = 0.50
GENERATOR_KEYS = ("question", "step_by_step_solution", "final_answer")

def generate_question(topic: str, difficulty: str = "Medium", max_retries: int = 3,
                      anchors: list[dict] | None = None, difficulty_feedback: str | None = None):
    """
    anchors: scored PDF questions on the same topic (difficulty.get_anchors), shown to the
             model as concrete examples of the target difficulty.
    difficulty_feedback: "make it harder/easier" note from the previous difficulty check.
    """
    query = format_for_embedding(topic, difficulty)
    examples = retrieve_similar_questions(query, top_k=3)

    examples_text = ""
    for i, ex in enumerate(examples, 1):
        examples_text += f"Example {i} ({ex['topic']} - {ex['difficulty']}):\n{ex['question']}\n\n"

    system_prompt = (
        "You are an expert university mathematics professor. "
        "Analyze the style, notation, and difficulty of the provided example questions. "
        "Generate ONE original, mathematically valid question on the requested topic and difficulty. "
        "Respond ONLY with a valid JSON object containing these exact keys: "
        "'question', 'step_by_step_solution', 'final_answer'. "
        "'final_answer' must be a single exact value (e.g. a simplified fraction like 13/51, "
        "or an expression like 2*sqrt(3)); if a decimal is unavoidable, give at least 4 significant digits."
    )

    user_prompt = (
        f"Here are reference questions for style and level:\n\n{examples_text}"
        f"Now generate a NEW, ORIGINAL question on:\n"
        f"- Topic: {topic}\n"
        f"- Difficulty: {difficulty}\n"
        f"Do NOT copy the numbers or exact wording of the examples."
    )

    if anchors:
        low, high = LEVEL_RANGES[normalize_level(difficulty)]
        user_prompt += (
            f"\n\nDifficulty calibration: these questions come from the user's own course material, "
            f"scored on a 1-10 scale. Your question must score {low}-{high}/10 on this scale.\n"
            f"{DIFFICULTY_RUBRIC}\n\n{format_anchors(anchors)}\n\n"
            f"Use these ONLY to calibrate difficulty. Do NOT reuse their scenario "
            f"(same urns/cards/dice setup), numbers or wording."
        )
    if difficulty_feedback:
        user_prompt += f"\n\nIMPORTANT - feedback on the previous attempt: {difficulty_feedback}"

    best = None  # Least-overlapping attempt, kept in case none passes the copy threshold
    last_error = None

    for attempt in range(1, max_retries + 1):
        print(f"Generating question... (attempt {attempt}/{max_retries})")

        try:
            result = chat_json(system_prompt, user_prompt, role="general", temperature=0.4,
                               required_keys=GENERATOR_KEYS, purpose="generation")
        except LLMError as e:
            last_error = e
            print(f" -> This attempt failed: {e}")
            continue

        closest = find_most_overlapping_question(str(result.get("question", "")))
        overlap = closest["overlap"]
        print(f" -> Highest wording overlap with stored questions: {overlap}")

        result["max_overlap_with_existing"] = overlap
        result["closest_existing_question"] = closest["question"]
        result["reference_examples_used"] = examples

        if overlap < OVERLAP_THRESHOLD:
            result["warning"] = None
            return result

        print(" -> Too similar to a stored question (copy), regenerating...")
        if best is None or overlap < best["max_overlap_with_existing"]:
            best = result

    if best is None:
        # No attempt returned a usable answer
        raise LLMError(f"No question could be generated in {max_retries} attempts: {last_error}")

    best["warning"] = (
        f"All {max_retries} attempts shared too much wording with a stored question "
        f"(threshold {OVERLAP_THRESHOLD}). Returning the least-overlapping attempt "
        f"(overlap {best['max_overlap_with_existing']})."
    )
    print(f" -> WARNING: {best['warning']}")
    return best
