# Docs Assistant

Ask questions about a set of documents and get short answers with sources. When the
documents don't have the answer, it says "I don't know."

It's a retrieval-augmented generation (RAG) project built without a framework. It runs
locally on free models, and every design choice was checked against a test set.

## How it works

```mermaid
flowchart LR
    D[Markdown files] --> C[Split at headings] --> E[Embed] --> V[(Chroma)]
    Q[Question] --> S[Vector search, top 3]
    V --> S --> M[LLM replies in JSON] --> K{Valid citation?}
    K -- yes --> A[Answer + sources]
    K -- no --> R[I don't know]
```

The model has to say which retrieved sources it used. Code then checks that those sources
exist, and an answer without a valid one is replaced by a refusal. This shows where an answer
came from. It doesn't prove that the answer reads the source correctly.

## Results

There are 48 hand-written questions about a made-up shop. 10 of them can't be answered from
the documents. I made choices on the 24 `dev` questions and kept the 24 `test` questions for
the final comparison. An answer counts as correct only if search found the right section and
the answer has the expected fact, the right yes or no, and the right citation. For the 10
unanswerable questions, refusing is correct.

**Search (dev questions)**

| Method | Right section first | In top 3 | MRR |
|---|---|---|---|
| **Vector (used)** | **89%** | **100%** | **0.95** |
| Keyword (BM25) | 37% | 37% | 0.39 |
| Hybrid (vector + BM25) | 63% | 95% | 0.78 |
| LLM rewrite + hybrid | 68% | 95% | 0.82 |

**Full answers**

| Setup | Dev | Test |
|---|---|---|
| **Vector search, direct answer (used)** | **22/24** | **22/24** |
| Hybrid search, quote first | 22/24 | 18/24 |

What I learned:

- **Hybrid search made this project worse.** Customers rarely use the documents' words, so
  keyword matches mostly added noise. It may well help with product codes or exact names.
- **Read the graded answers.** The first grader passed "No, points expire after 12 months"
  because it contained the right fact. It now checks the yes or no as well.
- **Small prompt changes can backfire.** One extra formatting rule lowered the dev score
  from 22 to 20.

## Run it

Needs Python 3.10+ and [Ollama](https://ollama.com).

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Or use the terminal:

```bash
.venv/bin/python ask.py --index
.venv/bin/python ask.py "Can I return a gift card?"
```

Run the unit tests with `.venv/bin/python -m pytest`, and the evaluation with
`.venv/bin/python lesson_6.py`. The unit tests don't need Ollama.

To use your own documents, put Markdown files with `## ` headings in `docs/`, rebuild the
index, and replace `eval/questions.json` with questions about them.

## Files

| File | What it does |
|---|---|
| `llm.py` | The only file that talks to a model |
| `store.py` | Splits documents into chunks and saves them in Chroma |
| `retrieval.py` | Vector, BM25, hybrid and rewrite search |
| `assistant.py` | Builds the prompt and checks the citations |
| `evaluate.py`, `eval/` | Scoring and the test questions |
| `app.py`, `ask.py` | Web page and terminal version |
| `lesson_*.py` | The experiments, in the order I learned them (lesson 4 is `ask.py`) |

## Limits

- 24 test questions is a small set, so a gap of one or two questions could be chance.
- The documents and questions are made up and short. Real ones will be messier.
- It still makes mistakes. On the test set, it wrongly refused 2 questions it could have answered.
- Answers sometimes mention "source [1]" in the text.
- Each question is answered on its own, with no memory of the conversation.
