"""Fast tests for the parts that don't need a model. Run: .venv/bin/python -m pytest"""

import json

import pytest

from assistant import REFUSAL, Answer, check_reply
from evaluate import Question, contains, judge, load_questions
from llm import LLMError
from retrieval import bm25_scores, merge_rankings
from store import DOCS_FOLDER, Chunk, chunk_markdown, split_long_text

RETURNS = Chunk("returns.md", "Return window", "Returns > Return window\nReturn items within 45 days.")
DELIVERY = Chunk("orders.md", "Delivery times", "Orders > Delivery times\nDelivery takes 3 days.")
CHUNKS = [RETURNS, DELIVERY]


def reply(**data) -> str:
    return json.dumps(data)


def test_long_text_splits_between_paragraphs():
    assert split_long_text("aaaa\n\nbbbb\n\ncccc", max_chars=10) == ["aaaa\n\nbbbb", "cccc"]


def test_chunks_keep_their_headings():
    chunk = chunk_markdown(DOCS_FOLDER / "returns.md")[0]
    assert chunk.label == "returns.md > Return window"
    assert chunk.text.startswith("Returns > Return window\n")


def test_keyword_search_prefers_shared_rare_words():
    scores = bm25_scores("limescale in kettle", ["kettle warranty", "kettle limescale", "gift card"])
    assert scores.index(max(scores)) == 1
    assert scores[2] == 0


def test_merging_rewards_chunks_found_by_both_searches():
    other = Chunk("a.md", "A", "only in one list")
    assert merge_rankings([[other, RETURNS], [RETURNS, DELIVERY]], top_k=1) == [RETURNS]


def test_valid_citation_is_kept():
    answer = check_reply(reply(answer="45 days.", sources=[1, 1]), CHUNKS)
    assert answer.citations == [RETURNS]


@pytest.mark.parametrize("sources", [[], [0], [9], [-1]])
def test_answer_without_a_real_citation_becomes_a_refusal(sources):
    answer = check_reply(reply(answer="90 days.", sources=sources), CHUNKS)
    assert answer.refused and answer.citations == []


def test_invented_quote_becomes_a_refusal():
    raw = reply(quotes=["Return items within 90 days."], answer="90 days.", sources=[1])
    assert check_reply(raw, CHUNKS).refused


def test_real_quote_decides_the_citation():
    raw = reply(quotes=["delivery takes 3 days"], answer="3 days.", sources=[1])
    assert check_reply(raw, CHUNKS).citations == [DELIVERY]


def test_broken_json_gives_a_clear_error():
    with pytest.raises(LLMError):
        check_reply("not json", CHUNKS)


def test_facts_match_whole_words_only():
    assert contains("It costs $4.", "$4")
    assert not contains("I do not know", "no")
    assert not contains("12 months", "1")


def test_grader_catches_right_fact_with_wrong_yes_or_no():
    q = Question("x", "Do points expire?", RETURNS.label, ["12 months"], "yes")
    answer = Answer("No, points expire after 12 months.", [RETURNS], CHUNKS)
    assert judge(q, answer) == "wrong answer"


def test_grader_expects_refusal_when_documents_do_not_answer():
    q = Question("x", "Do you sell toasters?", None, [])
    assert judge(q, Answer(REFUSAL)) == "correct"
    assert judge(q, Answer("Yes!", [RETURNS], CHUNKS)) == "made up an answer"


def test_every_eval_question_points_to_a_real_section():
    sections = {c.label for path in DOCS_FOLDER.glob("*.md") for c in chunk_markdown(path)}
    for q in load_questions("dev") + load_questions("test"):
        assert q.section is None or (q.section in sections and q.facts)
