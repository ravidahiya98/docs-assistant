"""Lesson 3: chunking documents and saving them in a vector database.

Run all experiments:   .venv/bin/python lesson_3.py
Run only number 3:     .venv/bin/python lesson_3.py 3
"""

import random
import sys
import time

import chromadb
from chromadb.config import Settings

from lesson_2 import cosine_similarity
from llm import LLMError
from store import DOCS_FOLDER, build_index, chunk_markdown, search


def show(matches):
    for match in matches:
        print(f"    {match.score:.3f}  {match.chunk.source} > {match.chunk.section}")


def experiment_1_chunking():
    """Splitting one document into chunks."""
    for number, chunk in enumerate(chunk_markdown(DOCS_FOLDER / "kettle-x9.md"), start=1):
        print(f"--- Chunk {number}: {len(chunk.text)} characters\n{chunk.text}\n")


def experiment_2_build_the_index():
    """Embedding every chunk once and saving the result to disk."""
    start = time.perf_counter()
    count = build_index()
    print(f"Saved {count} chunks in {time.perf_counter() - start:.2f} seconds")


def experiment_3_search():
    """Searching the saved chunks, with and without a filter."""
    build_index()
    for question in ("I don't want this any more, can I send it back?",
                     "How do I clean the white crust inside?"):
        print(f"Question: {question}")
        show(search(question))
    question = "What is not covered?"
    print(f"\nQuestion: {question}\n  All files:")
    show(search(question, top_k=2))
    print("  Only kettle-x9.md:")
    show(search(question, top_k=2, source="kettle-x9.md"))


def experiment_4_scale():
    """Our hand-written search against Chroma, on 5,000 random vectors."""
    rng = random.Random(0)
    vectors = [[rng.gauss(0, 1) for _ in range(768)] for _ in range(5_000)]
    question = [rng.gauss(0, 1) for _ in range(768)]

    start = time.perf_counter()
    scores = [cosine_similarity(question, vector) for vector in vectors]
    exact = sorted(range(len(vectors)), key=lambda i: scores[i], reverse=True)[:10]
    print(f"By hand: {(time.perf_counter() - start) * 1000:.0f} ms")

    database = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    collection = database.create_collection(
        "scale-test", embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
    )
    ids = [str(i) for i in range(len(vectors))]
    for i in range(0, len(ids), 1_000):
        collection.add(ids=ids[i:i + 1_000], embeddings=vectors[i:i + 1_000])

    start = time.perf_counter()
    found = collection.query(query_embeddings=[question], n_results=10)["ids"][0]
    print(f"Chroma:  {(time.perf_counter() - start) * 1000:.0f} ms")
    print(f"Chroma found {len(set(found) & {str(i) for i in exact})} of the true top 10")


EXPERIMENTS = {
    "1": experiment_1_chunking,
    "2": experiment_2_build_the_index,
    "3": experiment_3_search,
    "4": experiment_4_scale,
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
