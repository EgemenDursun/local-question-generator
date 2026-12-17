import os
import re
import uuid
import ollama
import chromadb

EMBED_MODEL = "nomic-embed-text"

# The collection is opened in one place; ingest.py imports it from here.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
client = chromadb.PersistentClient(path=os.path.join(PROJECT_ROOT, "chroma_db"))
collection = client.get_or_create_collection(
    name="questions",
    metadata={"hnsw:space": "cosine"}
)


def format_for_embedding(topic: str, difficulty: str, question: str = "") -> str:
    # The SAME format is used for storing and for searching.
    text = f"Topic: {topic} | Difficulty: {difficulty}"
    if question:
        text += f" | Question: {question}"
    return text


def embed_document(text: str) -> list[float]:
    # nomic-embed-text expects stored texts to be prefixed with "search_document: "
    response = ollama.embed(model=EMBED_MODEL, input=f"search_document: {text}")
    return response["embeddings"][0]


def embed_query(text: str) -> list[float]:
    # ...and search texts with "search_query: "
    response = ollama.embed(model=EMBED_MODEL, input=f"search_query: {text}")
    return response["embeddings"][0]


def _query_by_vector(vector: list[float], top_k: int) -> list[dict]:
    count = collection.count()
    if count == 0:
        raise RuntimeError("The database is empty. Run `python src/ingest.py` from the project root first.")

    results = collection.query(query_embeddings=[vector], n_results=min(top_k, count))

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        # ChromaDB returns cosine distance (1 - cosine similarity).
        similarity = 1 - dist
        retrieved.append({
            "question": doc,
            "topic": meta["topic"],
            "difficulty": meta["difficulty"],
            "similarity": round(similarity, 4)
        })
    return retrieved


def retrieve_similar_questions(query: str, top_k: int = 3) -> list[dict]:
    # Finds example questions: short search text (query) -> stored questions (documents)
    return _query_by_vector(embed_query(query), top_k)


def _word_trigrams(text: str) -> set[tuple]:
    # Numbers are included: a question with only its numbers changed is still a copy
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
    return {tuple(words[i:i + 3]) for i in range(max(1, len(words) - 2))}


def word_overlap(a: str, b: str) -> float:
    """Jaccard similarity (0-1) of the two texts' word trigrams."""
    sa, sb = _word_trigrams(a), _word_trigrams(b)
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


def find_most_overlapping_question(question: str) -> dict:
    """
    Duplicate check: finds the stored question sharing the most wording with the new one.

    Not embedding-based: course questions share boilerplate ("Let X be a random variable
    with density...") so even unrelated ones score 0.95+ (median 0.947). Trigram overlap
    separates them clearly (distinct median 0.25, number-swapped copy 0.85).
    """
    docs = collection.get(include=["documents"])["documents"] or []
    if not docs:
        raise RuntimeError("The database is empty. Run `python src/ingest.py` from the project root first.")
    target = _word_trigrams(question)
    best_doc, best_score = docs[0], -1.0
    for doc in docs:
        other = _word_trigrams(doc)
        union = target | other
        score = len(target & other) / len(union) if union else 0.0
        if score > best_score:
            best_doc, best_score = doc, score
    return {"question": best_doc, "overlap": round(best_score, 4)}


def add_generated_question(topic: str, difficulty: str, question: str,
                           difficulty_score: int | None = None) -> str:
    """Stores a verified question so later duplicate checks also cover generated questions."""
    question_id = f"gen_{uuid.uuid4().hex[:12]}"
    vector = embed_document(format_for_embedding(topic, difficulty, question))
    metadata = {"topic": topic, "difficulty": difficulty, "source": "generated"}
    if difficulty_score is not None:
        metadata["difficulty_score"] = int(difficulty_score)
    collection.add(
        ids=[question_id],
        embeddings=[vector],
        documents=[question],
        metadatas=[metadata]
    )
    return question_id


# ---------------------------------------------------------------------------
# Questions read from PDFs
# ---------------------------------------------------------------------------

def add_pdf_question(question_id: str, topic: str, difficulty: str, difficulty_score: int,
                     question: str, source_file: str, page: int, solution: str = "") -> None:
    """Stores a PDF question. The id is a hash of its text, so re-reading a PDF adds no duplicates."""
    vector = embed_document(format_for_embedding(topic, difficulty, question))
    collection.upsert(
        ids=[question_id],
        embeddings=[vector],
        documents=[question],
        metadatas=[{
            "topic": topic,
            "difficulty": difficulty,
            "difficulty_score": int(difficulty_score),
            "source": "pdf",
            "source_file": source_file,
            "page": int(page),
            "solution": solution,
        }]
    )


def count_pdf_questions() -> int:
    return len(collection.get(where={"source": "pdf"}, include=[])["ids"])


def get_pdf_anchors(topic: str, top_k: int = 6, min_similarity: float = 0.0) -> list[dict]:
    """Returns the scored PDF questions closest to the topic ([] if none), used as difficulty anchors."""
    pdf_count = count_pdf_questions()
    if pdf_count == 0:
        return []

    results = collection.query(
        query_embeddings=[embed_query(f"Topic: {topic}")],
        n_results=min(top_k, pdf_count),
        where={"source": "pdf"},
    )
    anchors = []
    for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0],
                               results["distances"][0]):
        similarity = 1 - dist
        if similarity < min_similarity:
            continue
        anchors.append({
            "question": doc,
            "topic": meta["topic"],
            "difficulty": meta["difficulty"],
            "difficulty_score": meta.get("difficulty_score"),
            "source_file": meta.get("source_file"),
            "page": meta.get("page"),
            "similarity": round(similarity, 4),
        })
    return anchors
