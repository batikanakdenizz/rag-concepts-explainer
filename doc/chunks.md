--- embeddings-and-vector-search.md ---
Source: https://learn.microsoft.com/en-us/azure/foundry-local/tutorials/tutorial-build-rag-app

# Embeddings and Vector Search

Embedding models convert text into numerical vectors for similarity search. Each vector represents the semantic meaning of a piece of text, so similar documents produce vectors that are close together in the embedding space.

To find documents that relate to a query, you compare the query's embedding against every document embedding using cosine similarity. Cosine similarity measures how close two vectors are in direction, regardless of magnitude. Values near 1.0 indicate high similarity.

For a small collection, this works by ranking all documents by similarity and returning the top matches. For larger datasets, a dedicated vector database is typically used instead of comparing against every document one by one.

Generating embeddings and comparing them with cosine similarity is the mechanism behind the "retrieve" step of retrieval-augmented generation: it is how a system decides which pieces of text are relevant to a given question before handing them to a language model.


--- prompt-engineering-basics.md ---
Source: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/prompt-engineering

# Prompt Engineering Basics

Text prompts are how users interact with GPT models. As with all generative language models, GPT models attempt to produce the next series of words that are most likely to follow from the previous text. Regardless of the prompt that is provided, the model is simply responding with what it determines is most likely, given its training data and training targets.

With the Chat Completion API, distinct sections of the prompt are sent to the API as an array of dictionaries with associated roles: system, user, and assistant.



--- prompt-engineering-basics.md ---
 Prompt components

Instructions: instructions to the model on what to do. Simple in concept, they can be complex in practice.

Primary content: text that the model processes or transforms, typically used together with instructions. A simple example is language translation, where the source text is the primary content and "Translate to French" is an instruction.

Examples: successful prompts often rely on "one-shot" or "few-shot" learning, which means including one or more examples of the desired behavior of the model, typically as input-output pairs. Using prompts with no examples is called "zero-shot" learning.

Cue: a "jumpstart" for the output of the model, helping to direct it to the desired output. Cues are often a prefix that the model can build onto, such as suggesting a specific output format.

Supporting content: information that the model can use to influence the output without being the main target of the task, such as the current date, the name of the user, or user preferences.



--- prompt-engineering-basics.md ---
 Best practices

Be specific: leave as little to interpretation as possible.

Be descriptive: use analogies to clarify intent.

Double down: sometimes you need to repeat yourself to the model — give instructions before and after the primary content, or use both an instruction and a cue.

Order matters: the order in which information is presented to the model can impact the output. Models can be susceptible to recency bias, meaning information at the end of the prompt might have more influence over the output than information at the beginning.

Give the model an "out": provide an alternative path if the model is unable to complete the assigned task, for example instructing it to respond with "not found" if the answer isn't present in the given context. This helps the model avoid generating false responses.

Provide grounding context: one of the most effective ways to produce reliable answers is to give the model data to draw its responses from. The closer the source material is to the final form of the desired answer, the less work the model needs to do, which means less opportunity for error.


--- rag-concepts-overview.md ---
Source: https://learn.microsoft.com/en-us/training/modules/rag-fundamentals/

# Introduction to Retrieval-Augmented Generation Concepts

Retrieval-augmented generation (RAG) helps generative AI applications produce responses that are grounded in relevant information. A RAG solution prepares, retrieves, and uses data to generate answers.



--- rag-concepts-overview.md ---
 Learning objectives

A good understanding of RAG covers:

Explaining the purpose and benefits of retrieval-augmented generation (RAG). Describing how data is prepared for retrieval. Describing how a RAG solution retrieves relevant information and uses it to generate a grounded response. Identifying considerations for evaluating and improving a RAG solution.



--- rag-concepts-overview.md ---
 The stages of a RAG solution

A RAG solution generally involves these stages, covered as separate topics: understanding what retrieval-augmented generation is, preparing data for retrieval (so it can be searched efficiently), retrieving relevant information for a given query and using it to generate a grounded response, and evaluating a RAG solution to identify ways to improve its accuracy and relevance.


--- rag-in-foundry.md ---
Source: https://learn.microsoft.com/en-us/azure/foundry/concepts/retrieval-augmented-generation

# Retrieval Augmented Generation (RAG) and Indexes in Microsoft Foundry

Retrieval augmented generation (RAG) is a pattern that combines search with large language models (LLMs) so responses are grounded in your data.

Large language models (LLMs) like ChatGPT are trained on public internet data that was available when the model was trained. The public data might not be sufficient for your needs. For example, you might want answers based on private documents, or you might need up-to-date information.

RAG addresses this by retrieving relevant content from your data and including it in the model input. The model can then generate responses grounded in the retrieved content.



--- rag-in-foundry.md ---
 Key concepts for RAG

Grounding data: retrieved content you provide to the model to reduce guessing. Index: a data structure optimized for retrieval (keyword, semantic, vector, or hybrid search). Embeddings: numeric representations of content used for vector similarity search. System message and prompts: instructions that guide how the model uses retrieved content.



--- rag-in-foundry.md ---
 How does RAG work?

RAG follows a three-step flow:

Retrieve: when a user asks a question, the application queries an index or data store to find relevant content. Augment: the app combines the user's question and the retrieved content (grounding data) into a prompt. Generate: the model receives the augmented prompt and generates a response grounded in the retrieved content, reducing inaccuracies and enabling accurate citations.



--- rag-in-foundry.md ---
 What is an index and why do I need it?

RAG works best when you can retrieve relevant content quickly and consistently. An index helps by organizing your content for efficient retrieval. Many RAG solutions use an index that supports one or more of these retrieval modes: keyword search, semantic search, vector search, and hybrid search (keyword + vector, sometimes with semantic ranking). An index can also store fields that improve citation quality, such as document titles, URLs, or file names.



--- rag-in-foundry.md ---
 Limitations and troubleshooting

RAG quality depends on content preparation, retrieval configuration, and prompt design. Poor data preparation or indexing strategy directly impacts response quality. If retrieval returns irrelevant or incomplete passages, the model can still produce incomplete or inaccurate answers despite grounding. Even with retrieved content, models can still generate inaccurate responses — this is called hallucination despite grounding. Enabling citations and using clear system messages and prompts to instruct the model to stick to retrieved content helps mitigate this.


--- what-is-foundry-local.md ---
Source: https://learn.microsoft.com/en-us/azure/foundry-local/what-is-foundry-local

# What is Foundry Local?

Foundry Local is an end-to-end local AI solution for shipping applications that run entirely on the user's device. It provides an easy-to-use SDK (C#, JavaScript, Rust, and Python), a curated catalog of optimized models, and automatic hardware acceleration, all in a lightweight package.

User data never leaves the device, responses start immediately with zero network latency, and the app works offline. There are no per-token costs and no backend infrastructure to maintain.



--- what-is-foundry-local.md ---
 Features

Lightweight runtime: the runtime handles model acquisition, hardware acceleration, model management, and inference via ONNX Runtime. It adds approximately 20 MB to an application package, making it practical to embed AI directly into applications where size matters.

Curated model catalog: a catalog of high-quality models optimized for on-device use across a wide range of consumer hardware, covering chat completions and audio transcription. Every model goes through extensive quantization and compression to deliver the best balance of quality and performance.

Automatic hardware acceleration: Foundry Local detects the available hardware on the user's device and selects the best execution provider. It accelerates inference on GPUs and NPUs when available and falls back to CPU seamlessly, with no hardware detection code required.

Smart model management: Foundry Local handles the full lifecycle of models on end-user devices. Models download automatically on first use, are cached locally for instant subsequent launches, and the best-performing variant is selected for the user's specific hardware.

OpenAI-compatible API: supports OpenAI request and response formats. If an application already uses the OpenAI SDK, it can point to a Foundry Local endpoint with minimal code changes.



--- what-is-foundry-local.md ---
 Motivation for on-device AI

Foundry Local is ideal for applications that need to: keep sensitive data (audio, text, image, etc.) on the user's device; operate in limited-connectivity or offline environments; reduce per-token cloud inference costs; deliver low-latency AI responses for real-time interactions.



--- what-is-foundry-local.md ---
 Does Foundry Local send prompts or outputs to Microsoft?

Foundry Local runs inference entirely on the device. When an application sends prompts to a Foundry Local endpoint, prompts and model outputs are processed locally. Foundry Local can still use the network for model and component downloads (the first time a model runs) and optional diagnostics if a user chooses to share logs.



--- what-is-foundry-local.md ---
 Is an Azure subscription required?

No. Foundry Local runs entirely on local hardware. No Azure subscription is required.



--- what-is-foundry-local.md ---
 What platforms are supported?

Foundry Local supports Windows, macOS (Apple silicon), and Linux.


--- what-is-rag.md ---
Source: https://azure.microsoft.com/en-us/resources/cloud-computing-dictionary/what-is-retrieval-augmented-generation-rag

# What is RAG (Retrieval-Augmented Generation)?

Retrieval-augmented generation is an AI framework that involves the retrieval of relevant information from external sources to inform and enhance the generation of responses. RAG combines two complementary processes to create better AI outputs than using generation alone.



--- what-is-rag.md ---
 How RAG Works

The system operates through three main components working together:

The Retriever: This component searches through large datasets to locate information most relevant to a user's query. It pulls from databases, documents, or web sources.

The Generator: After retrieval, a pre-trained language model uses the found information as context to create coherent, informed responses. Common models include GPT or BART.

The Fusion Mechanism: This ensures retrieved information integrates smoothly into the generation process, enabling the system to produce outputs grounded in actual knowledge.



--- what-is-rag.md ---
 Why RAG Matters

The approach addresses key limitations in traditional language models. Rather than relying solely on patterns learned during training, RAG brings in current, specific information relevant to each question. This significantly reduces "hallucinations" - instances where AI generates plausible but false information.



--- what-is-rag.md ---
 Key Benefits

Improved accuracy through fact-based responses. Enhanced context by retrieving domain-specific information. Reduced costs compared to constantly retraining models. Greater transparency by citing sources. Domain customization for specialized applications. Scalability to handle vast knowledge bases.
