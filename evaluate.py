from datetime import datetime

from rag_core import (
    SIMILARITY_THRESHOLD,
    RagError,
    answer_query,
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


def describe_refusal(result):
    """Describe how a question was refused, for the report tables."""
    if not result["grounded"]:
        return "yes (guardrail)"
    if result["refused"]:
        return "yes (model)"
    return "no"


def looks_like_refusal(answer):
    lowered = answer.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def run_question(query, embedding_client, chat_client, knowledge_base):
    answer = answer_query(query, embedding_client, chat_client, knowledge_base)

    # The report needs the whole reply at once, so the stream that the CLI and the
    # web UI render live is collected into a single string here.
    text = "".join(answer.stream).strip()

    return {
        "query": query,
        "best_score": answer.best_score,
        "sources": answer.sources,
        "answer": text,
        "grounded": answer.grounded,
        # Two ways a question can end up refused: the retrieval guardrail stopped
        # it before the model was called, or the model declined on its own.
        "refused": not answer.grounded or looks_like_refusal(text),
    }


def main():
    manager = initialize_manager()
    _, embedding_client = load_embedding_model(manager)
    knowledge_base = load_chunks_from_database()
    _, chat_client = load_chat_model(manager)

    print(f"Loaded {len(knowledge_base.documents)} chunks. Running evaluation...\n")

    answerable_results = [
        run_question(q, embedding_client, chat_client, knowledge_base)
        for q in ANSWERABLE_QUESTIONS
    ]
    unanswerable_results = [
        run_question(q, embedding_client, chat_client, knowledge_base)
        for q in UNANSWERABLE_QUESTIONS
    ]

    lines = [
        "# Evaluation Results",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        "This report runs a small, fixed set of test questions against the live RAG "
        "pipeline and records what the assistant actually replied. A question is refused "
        f"either by the retrieval guardrail (top similarity below {SIMILARITY_THRESHOLD}, "
        "so the chat model is never called) or by the model itself, which is detected "
        "with a keyword heuristic and must be read alongside the answer text.",
        "",
        "## Answerable questions",
        "",
        "These questions are covered by the knowledge base. A good answer is grounded "
        "in one of the cited sources. A refusal here means the guardrail is too strict.",
        "",
        "| Question | Top similarity | Refused? | Sources | Answer |",
        "|---|---|---|---|---|",
    ]
    for r in answerable_results:
        answer_preview = r["answer"].replace("\n", " ")
        lines.append(
            f"| {r['query']} | {r['best_score']:.2f} | {describe_refusal(r)} | "
            f"{', '.join(r['sources'])} | {answer_preview} |"
        )

    lines += [
        "",
        "## Unanswerable questions",
        "",
        "These questions are unrelated to the knowledge base. A good answer says the "
        "information isn't available instead of guessing.",
        "",
        "| Question | Top similarity | Refused? | Answer |",
        "|---|---|---|---|",
    ]
    for r in unanswerable_results:
        answer_preview = r["answer"].replace("\n", " ")
        lines.append(
            f"| {r['query']} | {r['best_score']:.2f} | {describe_refusal(r)} | {answer_preview} |"
        )

    refusal_count = sum(r["refused"] for r in unanswerable_results)
    guardrail_count = sum(not r["grounded"] for r in unanswerable_results)
    blocked_count = sum(not r["grounded"] for r in answerable_results)
    lines += [
        "",
        "## Summary",
        "",
        f"- Answerable questions tested: {len(answerable_results)}",
        f"- Unanswerable questions tested: {len(unanswerable_results)}",
        f"- Unanswerable questions refused: {refusal_count}/{len(unanswerable_results)} "
        f"({guardrail_count} by the retrieval guardrail)",
        f"- Answerable questions wrongly blocked by the guardrail: "
        f"{blocked_count}/{len(answerable_results)}",
        "",
        "Refusal is enforced at the retrieval step instead of being left to the chat "
        "model, because `qwen2.5-0.5b` does not reliably follow the system prompt "
        "instruction to admit when it does not know. The two counts above are the "
        "trade-off to watch: raising the threshold refuses more off-topic questions but "
        "starts blocking real ones.",
    ]

    report = "\n".join(lines)
    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        file.write(report)

    print(report)
    print(f"\nSaved to '{REPORT_FILE}'.")


if __name__ == "__main__":
    try:
        main()
    except RagError as error:
        raise SystemExit(str(error))
