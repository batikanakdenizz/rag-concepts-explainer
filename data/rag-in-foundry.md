Source: https://learn.microsoft.com/en-us/azure/foundry/concepts/retrieval-augmented-generation

# Retrieval Augmented Generation (RAG) and Indexes in Microsoft Foundry

Retrieval augmented generation (RAG) is a pattern that combines search with large language models (LLMs) so responses are grounded in your data.

Large language models (LLMs) like ChatGPT are trained on public internet data that was available when the model was trained. The public data might not be sufficient for your needs. For example, you might want answers based on private documents, or you might need up-to-date information.

RAG addresses this by retrieving relevant content from your data and including it in the model input. The model can then generate responses grounded in the retrieved content.

## Key concepts for RAG

Grounding data: retrieved content you provide to the model to reduce guessing. Index: a data structure optimized for retrieval (keyword, semantic, vector, or hybrid search). Embeddings: numeric representations of content used for vector similarity search. System message and prompts: instructions that guide how the model uses retrieved content.

## How does RAG work?

RAG follows a three-step flow:

Retrieve: when a user asks a question, the application queries an index or data store to find relevant content. Augment: the app combines the user's question and the retrieved content (grounding data) into a prompt. Generate: the model receives the augmented prompt and generates a response grounded in the retrieved content, reducing inaccuracies and enabling accurate citations.

## What is an index and why do I need it?

RAG works best when you can retrieve relevant content quickly and consistently. An index helps by organizing your content for efficient retrieval. Many RAG solutions use an index that supports one or more of these retrieval modes: keyword search, semantic search, vector search, and hybrid search (keyword + vector, sometimes with semantic ranking). An index can also store fields that improve citation quality, such as document titles, URLs, or file names.

## Limitations and troubleshooting

RAG quality depends on content preparation, retrieval configuration, and prompt design. Poor data preparation or indexing strategy directly impacts response quality. If retrieval returns irrelevant or incomplete passages, the model can still produce incomplete or inaccurate answers despite grounding. Even with retrieved content, models can still generate inaccurate responses — this is called hallucination despite grounding. Enabling citations and using clear system messages and prompts to instruct the model to stick to retrieved content helps mitigate this.
