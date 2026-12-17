import os
from generator import generate_question
from verifier import verify_question
from retriever import add_generated_question, count_pdf_questions
from llm_client import LLMError, usage_summary
from difficulty import get_anchors, assess_difficulty, normalize_level
from pdf_reader import ingest_pdf

# Maximum number of times a question that fails verification is regenerated
MAX_ROUNDS = 3


def print_question(output: dict) -> None:
    print("\n=== GENERATED QUESTION ===")
    print(output.get("question"))
    print("\n=== STEP-BY-STEP SOLUTION ===")
    print(output.get("step_by_step_solution"))
    print("\n=== FINAL ANSWER ===")
    print(output.get("final_answer"))
    if output.get("warning"):
        print(f"\n!!! WARNING: {output['warning']}")


def print_verdict(verdict: dict) -> None:
    py = verdict["python_check"]
    print("\n=== VERIFICATION REPORT ===")
    print(f"Python code used:\n{py.get('code')}")
    print(f"Valid?              : {verdict.get('is_valid')}")
    critic = verdict.get("llm_is_valid")
    print(f"  Critic verdict    : {'skipped (no Python result)' if critic is None else critic}")
    match = verdict.get("numeric_match")
    print(f"  Matches Python    : {'could not compare' if match is None else match}")
    print(f"Python result       : {py.get('python_answer')}")
    if not py.get("success"):
        print(f"Python error        : {py.get('error')} (attempts: {py.get('attempts')})")
    print(f"Issues found        : {verdict.get('issues')}")
    print(f"Corrected answer    : {verdict.get('corrected_answer')}")


def print_difficulty(check: dict) -> None:
    low, high = check["target_range"]
    status = {"ok": "ON TARGET", "too_easy": "TOO EASY", "too_hard": "TOO HARD"}[check["status"]]
    print("\n=== DIFFICULTY CHECK (vs. PDF questions) ===")
    print(f"Score: {check['score']}/10 ({check['level']}) | Target: {low}-{high}/10 -> {status}")
    if check.get("reason"):
        print(f"Reason: {check['reason']}")


def generate_flow():
    topic = input("Topic for the question? (e.g. Conditional Probability, Eigenvalues): ").strip()
    difficulty = normalize_level(input("Difficulty? (Easy / Medium / Hard): ").strip() or "Medium")

    anchors = get_anchors(topic)
    if anchors:
        print(f"\nFound {len(anchors)} reference questions from PDFs on this topic "
              f"(scores: {', '.join(str(a['difficulty_score']) for a in anchors)}). "
              "Difficulty will be calibrated against them.")
    else:
        print("\nNo PDF questions on this topic; difficulty will not be checked.")

    difficulty_feedback = None
    for round_no in range(1, MAX_ROUNDS + 1):
        print(f"\n--- Generating (round {round_no}/{MAX_ROUNDS}) ---")
        try:
            output = generate_question(topic=topic, difficulty=difficulty, anchors=anchors,
                                       difficulty_feedback=difficulty_feedback)
        except LLMError as e:
            print(f"\nCould not generate a question: {e}")
            return
        print_question(output)

        # Difficulty is checked before verification, so off-target questions skip verification
        difficulty_feedback = None
        check = assess_difficulty(str(output.get("question", "")), difficulty, anchors)
        if check:
            print_difficulty(check)
            if check["status"] != "ok":
                if round_no < MAX_ROUNDS:
                    difficulty_feedback = check["feedback"]
                    print("\n>>> Difficulty off target, regenerating with feedback...")
                    continue
                print("\n!!! Difficulty still off target in the last round; verifying anyway.")

        print("\n--- Verifying ---")
        verdict = verify_question(
            question=str(output.get("question", "")),
            solution=str(output.get("step_by_step_solution", "")),
            final_answer=str(output.get("final_answer", ""))
        )
        print_verdict(verdict)

        if verdict.get("is_valid"):
            if output.get("warning"):
                # Too similar to an existing question; keep it out of the database
                print("\nThe question is valid but too similar to an existing one, so it was not saved.")
            else:
                new_id = add_generated_question(topic, difficulty, str(output["question"]),
                                                difficulty_score=check["score"] if check else None)
                print(f"\nQuestion verified and saved to the database (id: {new_id}).")
            return

        if round_no < MAX_ROUNDS:
            print("\n>>> The question failed verification, regenerating...")

    print(f"\n!!! No question passed verification in {MAX_ROUNDS} rounds. "
          "The last question was NOT saved; check the report above.")


def pdf_flow():
    raw = input("Path to the PDF file (you can drag it into the terminal): ").strip()
    # Drag-and-drop paths may arrive quoted or with "\ " escapes
    path = os.path.expanduser(raw.strip("'\"").replace("\\ ", " "))
    if not os.path.isfile(path):
        print(f"File not found: {path}")
        return
    ingest_pdf(path)
    print(f"PDF questions in memory: {count_pdf_questions()}")


def main():
    print("=== Local Question Generator (Local RAG + Verifier) ===")
    print("1) Generate a question")
    print("2) Read questions from a PDF (save to memory)")
    choice = input("Choice [1]: ").strip() or "1"
    try:
        if choice == "2":
            pdf_flow()
        else:
            generate_flow()
    finally:
        print("\n" + usage_summary())


if __name__ == "__main__":
    main()
