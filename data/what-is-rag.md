Source: https://azure.microsoft.com/en-us/resources/cloud-computing-dictionary/what-is-retrieval-augmented-generation-rag

# What is RAG (Retrieval-Augmented Generation)?

Retrieval-augmented generation is an AI framework that involves the retrieval of relevant information from external sources to inform and enhance the generation of responses. RAG combines two complementary processes to create better AI outputs than using generation alone.

## How RAG Works

The system operates through three main components working together:

The Retriever: This component searches through large datasets to locate information most relevant to a user's query. It pulls from databases, documents, or web sources.

The Generator: After retrieval, a pre-trained language model uses the found information as context to create coherent, informed responses. Common models include GPT or BART.

The Fusion Mechanism: This ensures retrieved information integrates smoothly into the generation process, enabling the system to produce outputs grounded in actual knowledge.

## Why RAG Matters

The approach addresses key limitations in traditional language models. Rather than relying solely on patterns learned during training, RAG brings in current, specific information relevant to each question. This significantly reduces "hallucinations" - instances where AI generates plausible but false information.

## Key Benefits

Improved accuracy through fact-based responses. Enhanced context by retrieving domain-specific information. Reduced costs compared to constantly retraining models. Greater transparency by citing sources. Domain customization for specialized applications. Scalability to handle vast knowledge bases.
