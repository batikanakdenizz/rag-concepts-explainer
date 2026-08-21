import pytest

from evaluate import describe_refusal, looks_like_refusal


class TestLooksLikeRefusal:
    @pytest.mark.parametrize(
        "answer",
        [
            "I don't know the answer to that.",
            "The context does not contain that information.",
            "There is no information about that here.",
            "I cannot find that in the provided context.",
            "That is not mentioned in the documents.",
        ],
    )
    def test_recognises_the_model_declining(self, answer):
        assert looks_like_refusal(answer) is True

    def test_is_not_fooled_by_a_normal_answer(self):
        assert looks_like_refusal("Foundry Local runs models on your own device.") is False

    def test_ignores_capitalisation(self):
        assert looks_like_refusal("NO INFORMATION on that topic.") is True


class TestDescribeRefusal:
    def test_separates_a_guardrail_refusal_from_a_model_refusal(self):
        blocked = {"grounded": False, "refused": True}
        declined = {"grounded": True, "refused": True}
        assert describe_refusal(blocked) == "yes (guardrail)"
        assert describe_refusal(declined) == "yes (model)"

    def test_an_answered_question_is_not_a_refusal(self):
        assert describe_refusal({"grounded": True, "refused": False}) == "no"
