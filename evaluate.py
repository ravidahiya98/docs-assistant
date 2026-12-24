"""Measures the assistant against eval/questions.json.

Each question lists the section that answers it and words the answer should contain.
Questions with no section can't be answered from the documents; refusing is correct.
"dev" questions are for making choices. "test" questions are for the final score only.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from assistant import ask
from retrieval import retrieve

QUESTIONS_FILE = Path(__file__).parent / "eval" / "questions.json"


@dataclass
class Question:
    id: str
    question: str
    section: str | None  # None means the documents don't answer it
    facts: list[str]     # the answer must contain at least one of these
    yes_or_no: str | None = None  # for yes/no questions, the right one


@dataclass
class Result:
    question: Question
    answer: str
    outcome: str  # "correct" or what went wrong


def load_questions(split: str) -> list[Question]:
    rows = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    return [Question(**row) for row in rows if row["id"].startswith(split)]


def score_search(questions: list[Question], *, method: str) -> dict[str, float]:
    """How well search finds the right section. Doesn't use answers at all."""
    answerable = [q for q in questions if q.section]
    first = top_3 = reciprocal = 0
    for q in answerable:
        labels = [chunk.label for chunk in retrieve(q.question, method=method, top_k=10)]
        rank = labels.index(q.section) + 1 if q.section in labels else None
        if rank:
            first += rank == 1
            top_3 += rank <= 3
            reciprocal += 1 / rank
    total = len(answerable)
    return {"first": first / total, "top 3": top_3 / total, "MRR": reciprocal / total}


def contains(text: str, fact: str) -> bool:
    """Whole-word match, so "no" isn't found inside "not" and "1" isn't found inside "12"."""
    return re.search(rf"(?<!\w){re.escape(fact.strip().lower())}(?!\w)", text.lower()) is not None


def judge(q: Question, answer) -> str:
    """Give one outcome per question, naming the first thing that went wrong."""
    if q.section is None:
        return "correct" if answer.refused else "made up an answer"
    if q.section not in [chunk.label for chunk in answer.retrieved]:
        return "search missed it"
    if answer.refused:
        return "refused wrongly"
    if not any(contains(answer.text, fact) for fact in q.facts):
        return "wrong answer"
    first_word = re.match(r"\w*", answer.text.lower()).group()
    if q.yes_or_no and first_word in {"yes", "no"} - {q.yes_or_no}:
        return "wrong answer"  # has the right fact, but says the opposite
    if q.section not in [chunk.label for chunk in answer.citations]:
        return "wrong citation"
    return "correct"


def score_answers(questions: list[Question], *, method: str, style: str) -> list[Result]:
    results = []
    for q in questions:
        answer = ask(q.question, method=method, style=style)
        results.append(Result(q, answer.text, judge(q, answer)))
    return results
