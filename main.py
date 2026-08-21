from rag_core import (
    DATABASE_FILE,
    RagError,
    answer_query,
    initialize_manager,
    load_chat_model,
    load_chunks_from_database,
    load_embedding_model,
)


def main():
    manager = initialize_manager()

    embedding_model, embedding_client = load_embedding_model(
        manager,
        on_progress=lambda p: print(f"\rDownloading embedding model: {p:.1f}%", end="", flush=True),
    )
    print()

    knowledge_base = load_chunks_from_database()
    print(f"Loaded {len(knowledge_base.documents)} chunks from '{DATABASE_FILE}'.")

    chat_model, chat_client = load_chat_model(
        manager,
        on_progress=lambda p: print(f"\rDownloading chat model: {p:.1f}%", end="", flush=True),
    )
    print()

    print("\nModels loaded. Ready for questions.")
    print("\nThe knowledge base contains information about:")
    print("  - What retrieval-augmented generation (RAG) is and how it works")
    print("  - What Foundry Local is and how on-device AI works")
    print("  - How embeddings and vector search work")
    print("  - Prompt engineering basics")
    print("\nExample questions:")
    print('  "What is retrieval-augmented generation?"')
    print('  "What is Foundry Local?"')
    print('  "How does embedding-based search work?"')
    print('\nType "quit" to exit.\n')

    # Interactive query loop
    while True:
        query = input("Question: ").strip()
        if not query or query.lower() == "quit":
            break

        answer = answer_query(query, embedding_client, chat_client, knowledge_base)

        print("Answer: ", end="", flush=True)
        for piece in answer.stream:
            print(piece, end="", flush=True)
        print("\n")

    # Clean up
    embedding_model.unload()
    chat_model.unload()
    print("Models unloaded. Done!")


if __name__ == "__main__":
    try:
        main()
    except RagError as error:
        # Setup problems are reported as one sentence, not an SDK traceback.
        raise SystemExit(str(error))
