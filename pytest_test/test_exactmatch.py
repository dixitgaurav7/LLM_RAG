from deepeval import evaluate
from deepeval.metrics import ExactMatchMetric
from deepeval.test_case import LLMTestCase

metric = ExactMatchMetric(
    threshold=1.0,
    verbose_mode=True,
)


def test_exact_match_metric():
    test_case = LLMTestCase(
        input="Translate 'Hello, how are you?' in french",
        actual_output="Bonjour, comment ça va ?",
        expected_output="Bonjour, comment allez-vous ?"
    )

    evaluate(test_cases=[test_case], metrics=[metric])
