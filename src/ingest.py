import json
import os
from retriever import collection, embed_document, format_for_embedding


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_JSON_PATH = os.path.join(PROJECT_ROOT, "data", "sample_questions.json")


def load_and_index_questions(json_path=DEFAULT_JSON_PATH):
    with open(json_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    for q in questions:
        # Embedded in exactly the same format as retriever.py uses
        text_to_embed = format_for_embedding(q["topic"], q["difficulty"], q["question"])
        vector = embed_document(text_to_embed)

        # upsert = update if it exists, insert otherwise
        collection.upsert(
            ids=[q["id"]],
            embeddings=[vector],
            documents=[q["question"]],
            metadatas=[{"topic": q["topic"], "difficulty": q["difficulty"]}]
        )
        print(f"Added: {q['id']} (vector size: {len(vector)})")

    print(f"\n{collection.count()} questions stored in the database in total.")


if __name__ == "__main__":
    load_and_index_questions()