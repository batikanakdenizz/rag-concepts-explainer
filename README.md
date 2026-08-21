# RAG, Explained

A local, offline document Q&A assistant built with [Microsoft Foundry Local](https://learn.microsoft.com/en-us/azure/foundry-local/what-is-foundry-local). It answers questions about retrieval-augmented generation (RAG), Foundry Local, embeddings, and prompt engineering — using the RAG pattern itself to explain it, entirely on-device with zero network calls at inference time.

Built as part of a Microsoft summer internship program.

## What it does

The assistant retrieves the most relevant passages from a small, curated knowledge base and uses them as grounding context for a local language model's answer, instead of relying on the model's training data alone. Every answer is accompanied by the source file it was drawn from. When nothing in the knowledge base is close enough to the question, the assistant says so rather than answering from the model's general knowledge.

Two ways to use it:
- **CLI** (`main.py`) — a simple terminal chat loop.
- **Web UI** (`app.py`) — a Streamlit chat interface with example questions and source citations.

Both run fully offline after the one-time model download, backed by the same SQLite-stored knowledge base.

## Architecture

```
data/*.md  ──────────────►  ingest.py  ──────────────►  chunk_database.db
(source docs)              chunk + embed + store         (SQLite: content,
                                                            embedding, source)
                                                                 │
                                                                 ▼
                                              main.py / app.py
                                              embed query → retrieve top-k
                                              chunks → build grounded
                                              prompt → stream answer
```

- **Ingestion** (`ingest.py`): reads every file in `data/`, splits each one into passages on its `##` headings, embeds each passage in a single batch call, and stores `(content, embedding, source)` rows in `chunk_database.db`. Re-running it clears and rebuilds the table, so it's safe to run again after editing `data/`.
- **Retrieval + generation** (`rag_core.py`, shared by every entry point): loads the pre-computed chunks and embeddings from SQLite, embeds the incoming question, ranks chunks by cosine similarity, and builds a system prompt that instructs the model to answer only from the retrieved context. If the best match scores below `SIMILARITY_THRESHOLD`, the chat model is never called and a fixed "not in my knowledge base" reply is returned instead, with no citations — see [Known limitations](#known-limitations).
- **Models**: `qwen3-embedding-0.6b` for embeddings, `qwen2.5-0.5b` for chat — both small, fast, on-device models chosen for quick local inference over answer quality.

## Project structure

```
main.py                 CLI chat entry point
app.py                  Streamlit web UI
rag_core.py             Shared RAG logic (retrieval, prompting, model loading)
ingest.py               Builds chunk_database.db from data/
evaluate.py             Runs a fixed test set against the live pipeline
tests/                  Unit tests for the logic in rag_core.py
data/                   Source documents for the knowledge base (Markdown)
requirements.txt        Pinned runtime dependencies
requirements-dev.txt    Extra dependencies for running the tests
.streamlit/config.toml  Streamlit theme
EVALUATION.md           Generated evaluation report (see below)
```

## Prerequisites

- Windows, macOS, or Linux with at least 8 GB of RAM
- Python 3.11+

No separate Foundry Local install or Azure account is required — the SDK manages model download, caching, and inference itself.

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` installs the Windows build of the Foundry Local SDK (`foundry-local-sdk-winml`). On macOS/Linux, replace it with the cross-platform `foundry-local-sdk` package instead.

## Usage

**1. Build the knowledge base** (run once, or again after changing `data/`):

```bash
python ingest.py
```

This downloads the embedding model on first run, chunks the documents in `data/`, and writes `chunk_database.db`.

**2. Ask questions**, either:

```bash
python main.py        # terminal chat
```

or

```bash
streamlit run app.py  # web UI at http://localhost:8501
```

The chat model downloads on first run of either entry point.

## Tests

The unit tests cover the logic in `rag_core.py` — similarity scoring, ranking,
prompt construction, streaming and the refusal threshold — using stand-in clients,
so they need no models and run in a couple of seconds:

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Knowledge base

The knowledge base is intentionally meta: it teaches the concepts the assistant itself is built on. Each file in `data/` is sourced from official Microsoft documentation, with the original URL noted at the top of the file:

- `what-is-rag.md` — Azure Cloud Dictionary, "What is RAG?"
- `rag-concepts-overview.md` — Microsoft Learn, "Introduction to retrieval-augmented generation concepts"
- `rag-in-foundry.md` — Microsoft Learn, "Retrieval augmented generation (RAG) and indexes in Microsoft Foundry"
- `what-is-foundry-local.md` — Microsoft Learn, "What is Foundry Local?"
- `embeddings-and-vector-search.md` — Foundry Local RAG tutorial
- `prompt-engineering-basics.md` — Microsoft Learn, "Prompt engineering techniques"

Each file is split into passages on its `##` headings before embedding, so every retrieved chunk corresponds to one self-contained subsection.

## Evaluation

`evaluate.py` runs a fixed set of questions against the live pipeline — some answerable from the knowledge base, some not — and writes the results to [`EVALUATION.md`](EVALUATION.md):

```bash
python evaluate.py
```

**Findings from the current run:** all 5 answerable questions were answered correctly with accurate source citations, and none of them were blocked by the similarity threshold. All 4 unanswerable questions (general trivia, arithmetic, "tell a joke") were refused. Before the threshold was introduced, all 4 were answered from the model's own general knowledge despite the system prompt telling it to say when it doesn't know — see [Known limitations](#known-limitations).

## Known limitations

- **Refusal is enforced by a threshold, not by the model.** `qwen2.5-0.5b` is a 0.5B-parameter model chosen for speed, and it does not consistently follow the "say you don't know" instruction in the system prompt. Rather than depend on that, the pipeline refuses any question whose best-matching chunk scores below `SIMILARITY_THRESHOLD` (0.66) and never calls the model at all. The threshold is calibrated against the recorded evaluation scores, where off-topic questions peaked at 0.63 and on-topic ones bottomed out at 0.69. That margin is narrow and specific to this knowledge base: after changing the documents, re-run `evaluate.py` and check both counts in its summary, because a threshold set too high starts blocking questions the assistant could have answered.
- **Retrieval is brute-force.** `find_relevant` compares the query embedding against every stored chunk. This is fine at the current scale (22 chunks) but wouldn't scale to a large knowledge base without a proper vector index.
- **Chunking is heading-based only.** Splitting on `##` works well for these six documents because each subsection is a self-contained idea; it wouldn't generalize to documents without consistent heading structure.

## Tech stack

- [Microsoft Foundry Local](https://learn.microsoft.com/en-us/azure/foundry-local/what-is-foundry-local) — on-device model runtime and SDK
- SQLite (via Python's built-in `sqlite3`) — chunk and embedding storage
- [Streamlit](https://streamlit.io/) — web UI
