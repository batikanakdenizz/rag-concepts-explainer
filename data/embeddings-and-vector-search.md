Source: https://learn.microsoft.com/en-us/azure/foundry-local/tutorials/tutorial-build-rag-app

# Embeddings and Vector Search

Embedding models convert text into numerical vectors for similarity search. Each vector represents the semantic meaning of a piece of text, so similar documents produce vectors that are close together in the embedding space.

To find documents that relate to a query, you compare the query's embedding against every document embedding using cosine similarity. Cosine similarity measures how close two vectors are in direction, regardless of magnitude. Values near 1.0 indicate high similarity.

For a small collection, this works by ranking all documents by similarity and returning the top matches. For larger datasets, a dedicated vector database is typically used instead of comparing against every document one by one.

Generating embeddings and comparing them with cosine similarity is the mechanism behind the "retrieve" step of retrieval-augmented generation: it is how a system decides which pieces of text are relevant to a given question before handing them to a language model.
