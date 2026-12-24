"""Lesson 2: turning text into numbers, and searching by meaning.

Run all experiments:   .venv/bin/python lesson_2.py
Run only number 3:     .venv/bin/python lesson_2.py 3
"""

import math
import sys

from llm import LLMError, chat, embed

# Made-up shop policies. The model can't have seen these before.
DOCUMENTS = [
    "Return policy: unused items may be returned within 45 days for a refund.",
    "Standard delivery takes 3 to 5 working days and costs $4.",
    "The Zentro X9 kettle has a two-year warranty covering electrical faults.",
    "To remove limescale, boil equal parts water and white vinegar, then rinse.",
    "Our support team answers phone calls from 9am to 5pm, Monday to Friday.",
    "Gift cards never expire and cannot be exchanged for cash.",
    "The Zentro X9 kettle holds 1.7 litres and switches off when it boils.",
    "You can change or cancel an order until it leaves our warehouse.",
]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How closely two vectors point the same way. 1 means the same direction."""
    dot = sum(x * y for x, y in zip(a, b))
    length_a = math.sqrt(sum(x * x for x in a))
    length_b = math.sqrt(sum(y * y for y in b))
    return dot / (length_a * length_b)


def keyword_search(question: str, top_k: int = 3) -> list[tuple[int, str]]:
    """Old-style search: count the words shared with the question."""
    def words(text: str) -> set[str]:
        return {word.strip(".,:?!'\"").lower() for word in text.split()}

    scored = [(len(words(question) & words(doc)), doc) for doc in DOCUMENTS]
    matches = [pair for pair in scored if pair[0] > 0]
    return sorted(matches, key=lambda pair: pair[0], reverse=True)[:top_k]


def semantic_search(question: str, top_k: int = 3) -> list[tuple[float, str]]:
    """Search by meaning: compare the question's vector with every document's."""
    document_vectors = embed(DOCUMENTS, kind="document")
    question_vector = embed([question], kind="query")[0]
    scored = [
        (cosine_similarity(question_vector, vector), doc)
        for vector, doc in zip(document_vectors, DOCUMENTS)
    ]
    return sorted(scored, key=lambda pair: pair[0], reverse=True)[:top_k]


def experiment_1_look_at_a_vector():
    """What an embedding looks like."""
    vector = embed(["The kettle is broken."], kind="document")[0]
    print(f"{len(vector)} numbers. The first five: {[round(n, 3) for n in vector[:5]]}")


def experiment_2_similarity():
    """Which sentence does the model think is closest?"""
    base = "The kettle is broken."
    others = [
        "My water boiler stopped working.",
        "The kettle is blue.",
        "Paris is the capital of France.",
    ]
    base_vector, *other_vectors = embed([base, *others], kind="document")
    print(f"Compared with: {base}")
    for text, vector in zip(others, other_vectors):
        print(f"  {cosine_similarity(base_vector, vector):.3f}  {text}")


def experiment_3_keywords_vs_meaning():
    """Keyword search against search by meaning."""
    for question in ("I don't want this any more, can I send it back?",
                     "How do I clean the white crust inside?"):
        print(f"Question: {question}")
        for name, search in (("Keywords", keyword_search), ("Meaning", semantic_search)):
            print(f"  {name}:")
            for score, doc in search(question):
                print(f"    {score:.3f}  {doc}")
        print()


def experiment_4_first_rag():
    """Search first, then answer from what was found. This is RAG."""
    rules = {
        "role": "system",
        "content": (
            "Answer using only the text inside <document> tags. "
            "If the answer is not there, reply exactly: I don't know."
        ),
    }
    for question in ("I don't want this any more, can I send it back?",
                     "How long will my parcel take?",
                     "Do you sell toasters?"):
        found = semantic_search(question)
        context = "\n".join(f"<document>{doc}</document>" for _, doc in found)
        prompt = {"role": "user", "content": f"{context}\n\nQuestion: {question}"}
        print(f"Question: {question}")
        print(f"  Best match ({found[0][0]:.3f}): {found[0][1]}")
        print(f"  Answer: {chat([rules, prompt]).text}\n")


EXPERIMENTS = {
    "1": experiment_1_look_at_a_vector,
    "2": experiment_2_similarity,
    "3": experiment_3_keywords_vs_meaning,
    "4": experiment_4_first_rag,
}


def main():
    chosen = sys.argv[1:] or list(EXPERIMENTS)
    for number in chosen:
        if number not in EXPERIMENTS:
            sys.exit(f"No experiment {number}. Choose from: {', '.join(EXPERIMENTS)}")
        experiment = EXPERIMENTS[number]
        print(f"\n=== Experiment {number}: {experiment.__doc__}\n")
        experiment()


if __name__ == "__main__":
    try:
        main()
    except LLMError as error:
        sys.exit(f"\n{error}")
