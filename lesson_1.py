"""Lesson 1: how an LLM behaves.

Run all experiments:   .venv/bin/python lesson_1.py
Run only number 3:     .venv/bin/python lesson_1.py 3
"""

import sys

from llm import LLMError, chat


def user(text: str) -> dict:
    """Shortcut for building a user message."""
    return {"role": "user", "content": text}


def experiment_1_first_call():
    """One question, one answer, and what it cost in tokens."""
    reply = chat([user("Explain what an API is in one sentence.")])
    print(reply.text)
    print(f"\n[{reply.input_tokens} tokens in, {reply.output_tokens} tokens out]")


def experiment_2_no_memory():
    """The model remembers nothing between calls. We resend the history."""
    first = user("My favourite colour is teal. Just say OK.")
    question = user("What is my favourite colour?")

    first_reply = chat([first])

    without_history = chat([question])
    print("Without history:", without_history.text)

    history = [first, {"role": "assistant", "content": first_reply.text}, question]
    with_history = chat(history)
    print("\nWith history:   ", with_history.text)


def experiment_3_temperature():
    """Temperature controls how much randomness goes into picking each token."""
    prompt = [user("Invent a name for a coffee shop on the moon. Reply with the name only.")]
    for temperature in (0.0, 1.2):
        names = [chat(prompt, temperature=temperature).text for _ in range(3)]
        print(f"temperature={temperature}: {names}")


def experiment_4_grounding():
    """Same question, with and without the facts. This is the idea behind RAG."""
    question = "How many days do I have to return a Zentro X9 kettle?"
    print("No facts given:\n", chat([user(question)]).text)

    rules = {
        "role": "system",
        "content": (
            "Answer using only the text inside <document>. "
            "If the answer is not there, reply exactly: I don't know."
        ),
    }
    document = "<document>Zentro X9 kettles can be returned within 45 days.</document>"

    grounded = chat([rules, user(f"{document}\n\n{question}")])
    print("\nWith the document:\n", grounded.text)

    missing = chat([rules, user(f"{document}\n\nWhat colour is the Zentro X9?")])
    print("\nAsking for something the document doesn't say:\n", missing.text)


EXPERIMENTS = {
    "1": experiment_1_first_call,
    "2": experiment_2_no_memory,
    "3": experiment_3_temperature,
    "4": experiment_4_grounding,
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
