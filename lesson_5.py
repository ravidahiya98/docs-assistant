"""Lesson 5: measuring the assistant instead of guessing.

.venv/bin/python lesson_5.py
"""

import sys
from collections import Counter

from evaluate import load_questions, score_answers, score_search
from llm import LLMError
from store import build_index


def main():
    build_index()
    questions = load_questions("dev")

    print("Search only:")
    for name, value in score_search(questions, method="vector").items():
        print(f"  {name:6} {value:.0%}" if name != "MRR" else f"  {name:6} {value:.2f}")

    results = score_answers(questions, method="vector", style="direct")
    outcomes = Counter(result.outcome for result in results)
    print(f"\nFull answers: {outcomes['correct']} of {len(results)} correct")
    for outcome, count in outcomes.most_common():
        print(f"  {count:2}  {outcome}")

    print("\nWhat went wrong:")
    for result in results:
        if result.outcome != "correct":
            print(f"  {result.question.id}  {result.outcome}: {result.question.question}")
            print(f"          -> {result.answer}")


if __name__ == "__main__":
    try:
        main()
    except LLMError as error:
        sys.exit(f"\n{error}")
