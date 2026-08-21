import json
import sqlite3

import pytest

from helpers import FakeChatClient, FakeEmbeddingClient, vector_at
from rag_core import (
    NO_ANSWER_REPLY,
    SIMILARITY_THRESHOLD,
    TOP_K,
    Answer,
    KnowledgeBase,
    RagError,
    answer_query,
    build_context,
    build_messages,
    cosine_similarity,
    find_relevant,
    load_chunks_from_database,
    stream_chat,
)


# Points away from every chunk in the fixture below, so nothing clears the
# similarity threshold. Anything in the first quadrant would match "about boats".
UNRELATED_QUERY = [-1.0, -1.0]


@pytest.fixture
def knowledge_base():
    """Three chunks whose embeddings make the ranking easy to predict."""
    return KnowledgeBase(
        documents=["about cats", "also about cats", "about boats"],
        embeddings=[[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]],
        sources=["cats.md", "cats.md", "boats.md"],
    )


class TestCosineSimilarity:
    def test_identical_vectors_score_one(self):
        assert cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)

    def test_orthogonal_vectors_score_zero(self):
        assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)

    def test_opposite_vectors_score_minus_one(self):
        assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(-1.0)

    def test_length_does_not_matter_only_direction(self):
        assert cosine_similarity([1.0, 1.0], [5.0, 5.0]) == pytest.approx(1.0)

    def test_zero_vector_scores_zero_instead_of_dividing_by_zero(self):
        assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0


class TestFindRelevant:
    def test_returns_best_match_first(self, knowledge_base):
        results = find_relevant([1.0, 0.0], knowledge_base.embeddings, top_k=3)
        assert [index for index, _ in results] == [0, 1, 2]

    def test_returns_at_most_top_k_results(self, knowledge_base):
        assert len(find_relevant([1.0, 0.0], knowledge_base.embeddings, top_k=2)) == 2

    def test_defaults_to_the_shared_top_k_constant(self, knowledge_base):
        assert len(find_relevant([1.0, 0.0], knowledge_base.embeddings)) == TOP_K

    def test_pairs_each_index_with_its_score(self, knowledge_base):
        index, score = find_relevant([1.0, 0.0], knowledge_base.embeddings, top_k=1)[0]
        assert index == 0
        assert score == pytest.approx(1.0)

    def test_empty_knowledge_base_yields_no_results(self):
        assert find_relevant([1.0, 0.0], []) == []


class TestBuildContext:
    def test_tags_every_chunk_with_its_source(self, knowledge_base):
        context = build_context(
            knowledge_base.documents, knowledge_base.sources, [(0, 1.0), (2, 0.1)]
        )
        assert context.splitlines() == ["- (cats.md) about cats", "- (boats.md) about boats"]

    def test_keeps_the_ranking_order(self, knowledge_base):
        context = build_context(
            knowledge_base.documents, knowledge_base.sources, [(2, 0.9), (0, 0.1)]
        )
        assert context.index("about boats") < context.index("about cats")

    def test_no_results_gives_an_empty_context(self, knowledge_base):
        assert build_context(knowledge_base.documents, knowledge_base.sources, []) == ""


class TestBuildMessages:
    def test_produces_a_system_message_then_the_user_question(self):
        messages = build_messages("what is RAG?", "- (a.md) some context")
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[1]["content"] == "what is RAG?"

    def test_system_message_carries_the_retrieved_context(self):
        messages = build_messages("what is RAG?", "- (a.md) some context")
        assert "- (a.md) some context" in messages[0]["content"]

    def test_system_message_tells_the_model_to_stay_in_the_context(self):
        system_prompt = build_messages("q", "c")[0]["content"].lower()
        assert "only the provided context" in system_prompt


class TestStreamChat:
    def test_joins_the_streamed_pieces(self):
        client = FakeChatClient(pieces=("Hello", " world"))
        assert "".join(stream_chat(client, [])) == "Hello world"

    def test_skips_chunks_with_no_choices_or_no_content(self):
        # FakeChatClient ends with one empty-choices chunk and one None-content
        # chunk; neither may reach the caller or crash the loop.
        client = FakeChatClient(pieces=("only piece",))
        assert list(stream_chat(client, [])) == ["only piece"]


class TestAnswerQuery:
    def test_embeds_the_question_that_was_asked(self, knowledge_base):
        embedding_client = FakeEmbeddingClient([1.0, 0.0])
        answer_query("what about cats?", embedding_client, FakeChatClient(), knowledge_base)
        assert embedding_client.seen == ["what about cats?"]

    def test_a_relevant_question_is_answered_by_the_model(self, knowledge_base):
        chat_client = FakeChatClient(pieces=("a grounded ", "answer"))
        answer = answer_query("q", FakeEmbeddingClient([1.0, 0.0]), chat_client, knowledge_base)
        text = "".join(answer.stream)

        assert answer.grounded is True
        assert text == "a grounded answer"
        assert len(chat_client.calls) == 1

    def test_reports_the_best_retrieval_score(self, knowledge_base):
        answer = answer_query(
            "q", FakeEmbeddingClient([1.0, 0.0]), FakeChatClient(), knowledge_base
        )
        assert answer.best_score == pytest.approx(1.0)

    def test_cites_each_source_once_in_ranking_order(self, knowledge_base):
        answer = answer_query(
            "q", FakeEmbeddingClient([1.0, 0.0]), FakeChatClient(), knowledge_base, top_k=3
        )
        assert answer.sources == ["cats.md", "boats.md"]

    def test_passes_the_retrieved_chunks_to_the_model(self, knowledge_base):
        chat_client = FakeChatClient()
        answer = answer_query("q", FakeEmbeddingClient([1.0, 0.0]), chat_client, knowledge_base)
        list(answer.stream)

        system_prompt = chat_client.calls[0][0]["content"]
        assert "about cats" in system_prompt
        assert "about boats" not in system_prompt


class TestGuardrail:
    def test_an_unrelated_question_is_refused(self, knowledge_base):
        answer = answer_query(
            "q", FakeEmbeddingClient(UNRELATED_QUERY), FakeChatClient(), knowledge_base
        )
        assert answer.grounded is False
        assert "".join(answer.stream) == NO_ANSWER_REPLY

    def test_a_refused_question_never_reaches_the_chat_model(self, knowledge_base):
        chat_client = FakeChatClient()
        answer = answer_query("q", FakeEmbeddingClient(UNRELATED_QUERY), chat_client, knowledge_base)
        list(answer.stream)
        assert chat_client.calls == []

    def test_a_refused_question_cites_no_sources(self, knowledge_base):
        answer = answer_query(
            "q", FakeEmbeddingClient(UNRELATED_QUERY), FakeChatClient(), knowledge_base
        )
        assert answer.sources == []

    def test_a_refused_question_still_reports_its_score(self, knowledge_base):
        answer = answer_query(
            "q", FakeEmbeddingClient(UNRELATED_QUERY), FakeChatClient(), knowledge_base
        )
        assert answer.best_score == pytest.approx(-0.7071, abs=1e-4)
        assert answer.best_score < SIMILARITY_THRESHOLD

    def test_scores_just_above_the_threshold_are_answered(self):
        base = KnowledgeBase(["chunk"], [vector_at(SIMILARITY_THRESHOLD + 0.01)], ["a.md"])
        answer = answer_query("q", FakeEmbeddingClient([1.0, 0.0]), FakeChatClient(), base)
        assert answer.grounded is True

    def test_scores_just_below_the_threshold_are_refused(self):
        base = KnowledgeBase(["chunk"], [vector_at(SIMILARITY_THRESHOLD - 0.01)], ["a.md"])
        answer = answer_query("q", FakeEmbeddingClient([1.0, 0.0]), FakeChatClient(), base)
        assert answer.grounded is False

    def test_an_empty_knowledge_base_is_refused_rather_than_crashing(self):
        answer = answer_query(
            "q", FakeEmbeddingClient([1.0, 0.0]), FakeChatClient(), KnowledgeBase([], [], [])
        )
        assert answer.grounded is False
        assert answer.best_score == 0.0


class TestLoadChunksFromDatabase:
    def test_missing_database_points_the_user_at_the_ingestion_script(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(RagError, match="ingest.py"):
            load_chunks_from_database()

    def test_reads_back_the_stored_chunks(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        conn = sqlite3.connect("chunk_database.db")
        conn.execute(
            "CREATE TABLE CHUNK (Content TEXT, Embedding TEXT, Source TEXT, Id INTEGER PRIMARY KEY)"
        )
        conn.execute(
            "INSERT INTO CHUNK (Content, Embedding, Source) VALUES (?, ?, ?)",
            ("some text", json.dumps([0.5, 0.5]), "a.md"),
        )
        conn.commit()
        conn.close()

        base = load_chunks_from_database()

        # The embedding survives the round trip through JSON as numbers, not a string.
        assert base == KnowledgeBase(["some text"], [[0.5, 0.5]], ["a.md"])

    def test_unpacks_as_three_lists_that_share_an_index(self, knowledge_base):
        documents, embeddings, sources = knowledge_base
        assert (documents[1], embeddings[1], sources[1]) == (
            "also about cats",
            [0.9, 0.1],
            "cats.md",
        )


def test_answer_is_a_named_tuple_of_four_fields():
    assert Answer._fields == ("sources", "best_score", "grounded", "stream")
