"""Lesson 6: trying improvements and keeping only what the scores support.

Compare ideas on the dev questions:    .venv/bin/python lesson_6.py
Final score on the test questions:     .venv/bin/python lesson_6.py --test

Look at the test score only after choosing. If you tune until the test score goes up,
it stops telling you how the assistant does on questions it hasn't seen.
"""

import sys
from collections import Counter

from evaluate import load_questions, score_answers, score_search
from llm import LLMError
from retrieval import METHODS
from store import build_index


def compare_search(split: str):
    questions = load_questions(split)
    print(f"Search method   first   top 3   MRR     ({split} questions)")
    for method in METHODS:
        scores = score_search(questions, method=method)
        print(f"{method:14} {scores['first']:6.0%} {scores['top 3']:7.0%} {scores['MRR']:6.2f}")


def compare_answers(split: str, setups: list[tuple[str, str]]):
    questions = load_questions(split)
    print(f"\nFull answers ({len(questions)} {split} questions)")
    for method, style in setups:
        results = score_answers(questions, method=method, style=style)
        outcomes = Counter(result.outcome for result in results)
        print(f"\n{method} search + {style} prompt: {outcomes['correct']} correct")
        for result in results:
            if result.outcome != "correct":
                print(f"  {result.outcome}: {result.question.question}\n      -> {result.answer}")


def main():
    build_index()
    if "--test" in sys.argv:
        compare_answers("test", [("vector", "direct"), ("hybrid", "quote")])
    else:
        compare_search("dev")
        compare_answers("dev", [("vector", "direct"), ("vector", "tidy"),
                                ("vector", "quote"), ("hybrid", "quote")])


if __name__ == "__main__":
    try:
        main()
    except LLMError as error:
        sys.exit(f"\n{error}")
