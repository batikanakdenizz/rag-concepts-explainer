from rag_core import (
    DATABASE_FILE,
    build_context,
    build_messages,
    find_relevant,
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

    documents, doc_embeddings, sources = load_chunks_from_database()
    print(f"Loaded {len(documents)} chunks from '{DATABASE_FILE}'.")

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

        # Embed the query
        query_response = embedding_client.generate_embedding(query)
        query_embedding = query_response.data[0].embedding

        # Retrieve the most relevant documents
        results = find_relevant(query_embedding, doc_embeddings, top_k=2)
        context = build_context(documents, sources, results)
        messages = build_messages(query, context)

        # Stream the response
        print("Answer: ", end="", flush=True)
        for chunk in chat_client.complete_streaming_chat(messages):
            if chunk.choices:
                content = chunk.choices[0].delta.content
                if content:
                    print(content, end="", flush=True)
        print("\n")

    # Clean up
    embedding_model.unload()
    chat_model.unload()
    print("Models unloaded. Done!")


if __name__ == "__main__":
    main()
