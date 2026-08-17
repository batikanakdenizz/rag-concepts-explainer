Source: https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/prompt-engineering

# Prompt Engineering Basics

Text prompts are how users interact with GPT models. As with all generative language models, GPT models attempt to produce the next series of words that are most likely to follow from the previous text. Regardless of the prompt that is provided, the model is simply responding with what it determines is most likely, given its training data and training targets.

With the Chat Completion API, distinct sections of the prompt are sent to the API as an array of dictionaries with associated roles: system, user, and assistant.

## Prompt components

Instructions: instructions to the model on what to do. Simple in concept, they can be complex in practice.

Primary content: text that the model processes or transforms, typically used together with instructions. A simple example is language translation, where the source text is the primary content and "Translate to French" is an instruction.

Examples: successful prompts often rely on "one-shot" or "few-shot" learning, which means including one or more examples of the desired behavior of the model, typically as input-output pairs. Using prompts with no examples is called "zero-shot" learning.

Cue: a "jumpstart" for the output of the model, helping to direct it to the desired output. Cues are often a prefix that the model can build onto, such as suggesting a specific output format.

Supporting content: information that the model can use to influence the output without being the main target of the task, such as the current date, the name of the user, or user preferences.

## Best practices

Be specific: leave as little to interpretation as possible.

Be descriptive: use analogies to clarify intent.

Double down: sometimes you need to repeat yourself to the model — give instructions before and after the primary content, or use both an instruction and a cue.

Order matters: the order in which information is presented to the model can impact the output. Models can be susceptible to recency bias, meaning information at the end of the prompt might have more influence over the output than information at the beginning.

Give the model an "out": provide an alternative path if the model is unable to complete the assigned task, for example instructing it to respond with "not found" if the answer isn't present in the given context. This helps the model avoid generating false responses.

Provide grounding context: one of the most effective ways to produce reliable answers is to give the model data to draw its responses from. The closer the source material is to the final form of the desired answer, the less work the model needs to do, which means less opportunity for error.
