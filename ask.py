"""Lesson 4: ask questions in the terminal.

Build the index:   .venv/bin/python ask.py --index
One question:      .venv/bin/python ask.py "Can I return a gift card?"
Keep asking:       .venv/bin/python ask.py
"""

import sys

from assistant import ask
from llm import LLMError
from store import build_index


def print_answer(question: str):
    answer = ask(question)
    print(f"\n{answer.text}")
    for label in dict.fromkeys(chunk.label for chunk in answer.citations):
        print(f"  [{label}]")
    print()


def main():
    if sys.argv[1:] == ["--index"]:
        print(f"Saved {build_index()} chunks.")
    elif sys.argv[1:]:
        print_answer(" ".join(sys.argv[1:]))
    else:
        print("Ask a question, or press Enter to quit.")
        while question := input("> ").strip():
            print_answer(question)


if __name__ == "__main__":
    try:
        main()
    except LLMError as error:
        sys.exit(f"\n{error}")
    except (KeyboardInterrupt, EOFError):
        print()
