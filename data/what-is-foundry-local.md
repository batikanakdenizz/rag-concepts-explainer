Source: https://learn.microsoft.com/en-us/azure/foundry-local/what-is-foundry-local

# What is Foundry Local?

Foundry Local is an end-to-end local AI solution for shipping applications that run entirely on the user's device. It provides an easy-to-use SDK (C#, JavaScript, Rust, and Python), a curated catalog of optimized models, and automatic hardware acceleration, all in a lightweight package.

User data never leaves the device, responses start immediately with zero network latency, and the app works offline. There are no per-token costs and no backend infrastructure to maintain.

## Features

Lightweight runtime: the runtime handles model acquisition, hardware acceleration, model management, and inference via ONNX Runtime. It adds approximately 20 MB to an application package, making it practical to embed AI directly into applications where size matters.

Curated model catalog: a catalog of high-quality models optimized for on-device use across a wide range of consumer hardware, covering chat completions and audio transcription. Every model goes through extensive quantization and compression to deliver the best balance of quality and performance.

Automatic hardware acceleration: Foundry Local detects the available hardware on the user's device and selects the best execution provider. It accelerates inference on GPUs and NPUs when available and falls back to CPU seamlessly, with no hardware detection code required.

Smart model management: Foundry Local handles the full lifecycle of models on end-user devices. Models download automatically on first use, are cached locally for instant subsequent launches, and the best-performing variant is selected for the user's specific hardware.

OpenAI-compatible API: supports OpenAI request and response formats. If an application already uses the OpenAI SDK, it can point to a Foundry Local endpoint with minimal code changes.

## Motivation for on-device AI

Foundry Local is ideal for applications that need to: keep sensitive data (audio, text, image, etc.) on the user's device; operate in limited-connectivity or offline environments; reduce per-token cloud inference costs; deliver low-latency AI responses for real-time interactions.

## Does Foundry Local send prompts or outputs to Microsoft?

Foundry Local runs inference entirely on the device. When an application sends prompts to a Foundry Local endpoint, prompts and model outputs are processed locally. Foundry Local can still use the network for model and component downloads (the first time a model runs) and optional diagnostics if a user chooses to share logs.

## Is an Azure subscription required?

No. Foundry Local runs entirely on local hardware. No Azure subscription is required.

## What platforms are supported?

Foundry Local supports Windows, macOS (Apple silicon), and Linux.
