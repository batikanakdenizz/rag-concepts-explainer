"""Stand-ins for the Foundry Local clients, so the tests need no models."""

import math
from types import SimpleNamespace


def vector_at(similarity):
    """Build a unit vector whose cosine similarity with [1, 0] is `similarity`."""
    return [similarity, math.sqrt(1 - similarity * similarity)]


class FakeEmbeddingClient:
    """Returns a fixed embedding, and records the texts it was asked to embed."""

    def __init__(self, embedding):
        self.embedding = embedding
        self.seen = []

    def generate_embedding(self, text):
        self.seen.append(text)
        return SimpleNamespace(data=[SimpleNamespace(embedding=self.embedding)])


class FakeChatClient:
    """Streams back fixed pieces, and records the messages it was called with."""

    def __init__(self, pieces=("first ", "second")):
        self.pieces = pieces
        self.calls = []

    def complete_streaming_chat(self, messages):
        self.calls.append(messages)
        for piece in self.pieces:
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))]
            )
        # Real streams end with chunks that carry no usable content; the pipeline
        # has to skip both shapes rather than crash on them.
        yield SimpleNamespace(choices=[])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))])
