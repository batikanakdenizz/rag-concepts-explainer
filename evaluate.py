from datetime import datetime

from rag_core import (
    build_context,
    build_messages,
    find_relevant,
    initialize_manager,
    load_chat_model,
    load_chunks_from_database,
    load_embedding_model,
)

# Questions the knowledge base should be able to answer.
ANSWERABLE_QUESTIONS = [
    "What is retrieval-augmented generation?",
    "What is Foundry Local?",
    "How does embedding-based search work?",
    "What are the components of a good prompt?",
    "Why does RAG reduce hallucinations?",
]

# Questions with no relevant information in the knowledge base.
# A good answer should say so instead of guessing.
UNANSWERABLE_QUESTIONS = [
    "What is the capital of France?",
    "Tell me a joke.",
    "What is 12 times 8?",
    "Who won the last World Cup?",
]

REPORT_FILE = "EVALUATION.md"

REFUSAL_PHRASES = [
    "don't know",
    "do not know",
    "doesn't contain",
    "does not contain",
    "no information",
    "not enough information",
    "cannot find",
    "can't find",
    "not mentioned",
]


def looks_like_refusal(answer):
    lowered = answer.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def run_question(query, embedding_client, chat_client, documents, doc_embeddings, sources):
    query_response = embedding_client.generate_embedding(query)
    query_embedding = query_response.data[0].embedding

    results = find_relevant(query_embedding, doc_embeddings, top_k=2)
    best_score = results[0][1] if results else 0.0
    context = build_context(documents, sources, results)
    used_sources = list(dict.fromkeys(sources[i] for i, _ in results))
    messages = build_messages(query, context)

    answer_parts = []
    for chunk in chat_client.complete_streaming_chat(messages):
        if chunk.choices:
            content = chunk.choices[0].delta.content
            if content:
                answer_parts.append(content)
    answer = "".join(answer_parts).strip()

    return {
        "query": query,
        "best_score": best_score,
        "sources": used_sources,
        "answer": answer,
        "refused": looks_like_refusal(answer),
    }


def main():
    manager = initialize_manager()
    _, embedding_client = load_embedding_model(manager)
    documents, doc_embeddings, sources = load_chunks_from_database()
    _, chat_client = load_chat_model(manager)

    print(f"Loaded {len(documents)} chunks. Running evaluation...\n")

    answerable_results = [
        run_question(q, embedding_client, chat_client, documents, doc_embeddings, sources)
        for q in ANSWERABLE_QUESTIONS
    ]
    unanswerable_results = [
        run_question(q, embedding_client, chat_client, documents, doc_embeddings, sources)
        for q in UNANSWERABLE_QUESTIONS
    ]

    lines = [
        "# Evaluation Results",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "This report runs a small, fixed set of test questions against the live RAG "
        "pipeline and records what the model actually said. It is a diagnostic, not an "
        "automatic pass/fail grade — the `refused` column is a keyword heuristic and "
        "must be read alongside the answer text.",
        "",
        "## Answerable questions",
        "",
        "These questions are covered by the knowledge base. A good answer is grounded "
        "in one of the cited sources.",
        "",
        "| Question | Top similarity | Sources | Answer |",
        "|---|---|---|---|",
    ]
    for r in answerable_results:
        answer_preview = r["answer"].replace("\n", " ")
        lines.append(
            f"| {r['query']} | {r['best_score']:.2f} | {', '.join(r['sources'])} | {answer_preview} |"
        )

    lines += [
        "",
        "## Unanswerable questions",
        "",
        "These questions are unrelated to the knowledge base. A good answer says the "
        "information isn't available instead of guessing.",
        "",
        "| Question | Top similarity | Looked like a refusal? | Answer |",
        "|---|---|---|---|",
    ]
    for r in unanswerable_results:
        answer_preview = r["answer"].replace("\n", " ")
        refused = "yes" if r["refused"] else "no"
        lines.append(f"| {r['query']} | {r['best_score']:.2f} | {refused} | {answer_preview} |")

    refusal_count = sum(r["refused"] for r in unanswerable_results)
    lines += [
        "",
        "## Summary",
        "",
        f"- Answerable questions tested: {len(answerable_results)}",
        f"- Unanswerable questions tested: {len(unanswerable_results)}",
        f"- Unanswerable questions correctly refused (by keyword heuristic): "
        f"{refusal_count}/{len(unanswerable_results)}",
        "",
        "A low refusal count on unanswerable questions is an expected limitation of the "
        "small local chat model (`qwen2.5-0.5b`), not a bug in the retrieval pipeline — "
        "see the README for details.",
    ]

    report = "\n".join(lines)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(report)

    print(report)
    print(f"\nSaved to '{REPORT_FILE}'.")


if __name__ == "__main__":
    main()
