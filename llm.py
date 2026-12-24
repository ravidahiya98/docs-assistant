"""The only file that talks to a model.

Everything else calls chat() or embed(), so changing provider later means
changing this file only.
"""

import os
from dataclasses import dataclass

import requests

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")


class LLMError(Exception):
    """Something went wrong while calling the model."""


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int


def _post(path: str, body: dict) -> dict:
    """Send a request to Ollama and return the JSON answer as a dictionary."""
    try:
        response = requests.post(f"{OLLAMA_URL}{path}", json=body, timeout=120)
    except requests.ConnectionError as error:
        raise LLMError("Can't reach Ollama. Start it with: ollama serve") from error
    except requests.Timeout as error:
        raise LLMError("The model took longer than 2 minutes to answer.") from error

    if response.status_code == 404:
        raise LLMError(f"Model not found. Run: ollama pull {body['model']}")
    if not response.ok:
        raise LLMError(f"Ollama error {response.status_code}: {response.text}")
    return response.json()


def chat(
    messages: list[dict], *, temperature: float = 0.0, schema: dict | None = None
) -> Reply:
    """Send a conversation to the model and return its reply.

    Each message looks like {"role": "user", "content": "Hello"}.
    Roles: "system" (rules), "user" (the person), "assistant" (the model).
    Pass a JSON schema to make the model reply with JSON in that shape.
    """
    body = {
        "model": MODEL,
        "messages": messages,
        "stream": False,  # wait for the full answer instead of word by word
        "options": {"temperature": temperature},
    }
    if schema:
        body["format"] = schema
    data = _post("/api/chat", body)
    return Reply(
        text=data["message"]["content"].strip(),
        input_tokens=data.get("prompt_eval_count", 0),
        output_tokens=data.get("eval_count", 0),
    )


def embed(texts: list[str], *, kind: str) -> list[list[float]]:
    """Turn each text into a list of numbers that represents its meaning.

    kind is "document" for text we store and "query" for a user's question.
    This embedding model was trained to expect that label in front of the text.
    """
    if kind not in ("document", "query"):
        raise ValueError("kind must be 'document' or 'query'")
    labelled = [f"search_{kind}: {text}" for text in texts]
    return _post("/api/embed", {"model": EMBED_MODEL, "input": labelled})["embeddings"]
