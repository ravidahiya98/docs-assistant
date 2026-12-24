"""Different ways to find the right chunks. Lesson 6 compares them.

vector   search by meaning (lesson 3)
keyword  BM25, a classic ranking formula based on shared words
hybrid   both of the above, merged
rewrite  the model rewords the question first, then hybrid search runs on both versions
"""

import math
from collections import Counter

from llm import chat
from store import Chunk, all_chunks, search

DEFAULT_METHOD = "vector"
STOP_WORDS = set(
    "a an and are as at be been by can do does for from get has have how i if in is it "
    "its me my no not of on or our so that the them there they this to was we what when "
    "where which who will with you your".split()
)


def words(text: str) -> list[str]:
    """Lower-case words without punctuation, very common words, or a plural s."""
    cleaned = "".join(ch if ch.isalnum() else " " for ch in text.lower())
    return [
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in cleaned.split() if w not in STOP_WORDS
    ]


def bm25_scores(question: str, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Score each text. Rare shared words count for more; long texts are held back a little."""
    documents = [words(text) for text in texts]
    average_length = sum(len(d) for d in documents) / len(documents)
    containing = Counter(word for d in documents for word in set(d))

    scores = []
    for document in documents:
        counts = Counter(document)
        length_penalty = k1 * (1 - b + b * len(document) / average_length)
        score = 0.0
        for word in set(words(question)):
            rarity = math.log(1 + (len(documents) - containing[word] + 0.5) / (containing[word] + 0.5))
            score += rarity * counts[word] * (k1 + 1) / (counts[word] + length_penalty)
        scores.append(score)
    return scores


def vector_search(question: str, top_k: int) -> list[Chunk]:
    return [match.chunk for match in search(question, top_k=top_k)]


def keyword_search(question: str, top_k: int) -> list[Chunk]:
    chunks = all_chunks()
    scores = bm25_scores(question, [c.text for c in chunks])
    ranked = sorted(zip(scores, chunks), key=lambda pair: pair[0], reverse=True)
    return [chunk for score, chunk in ranked[:top_k] if score > 0]


def merge_rankings(rankings: list[list[Chunk]], top_k: int) -> list[Chunk]:
    """Reciprocal rank fusion: a chunk earns 1 / (60 + position) from every list it's in.

    It uses positions only, because cosine and BM25 scores are on different scales.
    """
    points = Counter()
    by_text = {}
    for ranking in rankings:
        for position, chunk in enumerate(ranking, start=1):
            points[chunk.text] += 1 / (60 + position)
            by_text[chunk.text] = chunk
    return [by_text[text] for text, _ in points.most_common(top_k)]


def hybrid_search(question: str, top_k: int) -> list[Chunk]:
    return merge_rankings([vector_search(question, 10), keyword_search(question, 10)], top_k)


def rewrite_question(question: str) -> str:
    """Ask the model for the words a help page would use."""
    return chat([
        {"role": "system", "content": (
            "Rewrite the customer's question as a short search query for a shop's help pages. "
            "Use the formal words a help page would use. Reply with the query only."
        )},
        {"role": "user", "content": question},
    ]).text


def rewrite_search(question: str, top_k: int) -> list[Chunk]:
    reworded = rewrite_question(question)
    return merge_rankings(
        [method(text, 10) for text in (question, reworded)
         for method in (vector_search, keyword_search)],
        top_k,
    )


METHODS = {
    "vector": vector_search,
    "keyword": keyword_search,
    "hybrid": hybrid_search,
    "rewrite": rewrite_search,
}


def retrieve(question: str, *, method: str = DEFAULT_METHOD, top_k: int = 3) -> list[Chunk]:
    return METHODS[method](question, top_k)
