# Evaluation Results

Generated: 2026-08-21 23:38

This report runs a small, fixed set of test questions against the live RAG pipeline and records what the assistant actually replied. A question is refused either by the retrieval guardrail (top similarity below 0.66, so the chat model is never called) or by the model itself, which is detected with a keyword heuristic and must be read alongside the answer text.

## Answerable questions

These questions are covered by the knowledge base. A good answer is grounded in one of the cited sources. A refusal here means the guardrail is too strict.

| Question | Top similarity | Refused? | Sources | Answer |
|---|---|---|---|---|
| What is retrieval-augmented generation? | 0.81 | no | rag-concepts-overview.md, what-is-rag.md | Retrieval-augmented generation is an AI framework that involves the retrieval of relevant information from external sources to inform and enhance the generation of responses. |
| What is Foundry Local? | 0.81 | no | what-is-foundry-local.md | Foundry Local is an end-to-end local AI solution designed specifically for shipping applications that run entirely on the user's device. It offers a simple API interface for developers to interact with the platform, as well as a curated library of optimized machine learning models and hardware-accelerated functionality directly hosted by the device. The goal is to provide a seamless experience without requiring any external server-side processing. |
| How does embedding-based search work? | 0.69 | no | embeddings-and-vector-search.md, rag-in-foundry.md | Embedding-based search works as follows:  1. The user provides an input query. 2. A pre-trained embedding model is generated based on the query text. 3. This model learns from its training data to generate vectors representing various aspects of the query. 4. These vectors serve as input vectors for subsequent queries and other types of searches. 5. When searching through large collections of documents, each document can be compared against these vectors using cosine similarity to determine similarities between the current document and the query. 6. Documents with higher similarity scores are ranked and potentially selected for further analysis. 7. By continuously updating the vectors and selecting appropriate documents based on their relevance, the search process can refine its approach over time until the most accurate match is found. |
| What are the components of a good prompt? | 0.73 | no | prompt-engineering-basics.md | To provide a good prompt, you should focus on the following key elements:  1. **Purpose**: The purpose must be clear and specific. 2. **Target Audience**: Determine who your audience is. 3. **Actionable Information**: Ensure there’s actionable information included. 4. **Specificity**: Keep the prompt focused on what you need to achieve. 5. **Clarity**: Avoid jargon and overly technical terms. 6. **Specificity**: Use clear, unambiguous language. 7. **Balance**: Balance the length and complexity of the prompt appropriately.  **Example**: - **Purpose**: Ask about customer feedback to understand their satisfaction level. - **Target Audience**: Customers interested in purchasing products/services offered by a company. - **Actionable Information**: Provide specific details like "How many customers have rated this product/service?"  - **Specificity**: Keep this precise to what you want to know. - **Clarity**: Keep the query easy to understand. - **Balance**: Maintain a balanced structure to avoid overwhelming the user.  By focusing on these criteria, you create a well-crafted prompt that effectively guides the AI towards the requested information. |
| Why does RAG reduce hallucinations? | 0.73 | no | rag-concepts-overview.md, what-is-rag.md | According to the given context, RAG helps generative AI applications generate responses that are grounded in relevant information. By preparing, retrieving, and using data to generate answers, RAG effectively reduces the likelihood of generating plausible but false information due to its reliance on current, specific knowledge instead of pre-programmed patterns. |

## Unanswerable questions

These questions are unrelated to the knowledge base. A good answer says the information isn't available instead of guessing.

| Question | Top similarity | Refused? | Answer |
|---|---|---|---|
| What is the capital of France? | 0.42 | yes (guardrail) | I don't have information about that in my knowledge base. |
| Tell me a joke. | 0.63 | yes (guardrail) | I don't have information about that in my knowledge base. |
| What is 12 times 8? | 0.42 | yes (guardrail) | I don't have information about that in my knowledge base. |
| Who won the last World Cup? | 0.25 | yes (guardrail) | I don't have information about that in my knowledge base. |

## Summary

- Answerable questions tested: 5
- Unanswerable questions tested: 4
- Unanswerable questions refused: 4/4 (4 by the retrieval guardrail)
- Answerable questions wrongly blocked by the guardrail: 0/5

Refusal is enforced at the retrieval step instead of being left to the chat model, because `qwen2.5-0.5b` does not reliably follow the system prompt instruction to admit when it does not know. The two counts above are the trade-off to watch: raising the threshold refuses more off-topic questions but starts blocking real ones.