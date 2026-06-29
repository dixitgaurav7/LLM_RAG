from deepeval.test_case import LLMTestCase;
from deepeval import evaluate;
from deepeval.metrics import ExactMatchMetric;

def test_first_exact_match():
    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="Paris",
        expected_output="Paris"
    )

    evaluate([test_case], metrics=[ExactMatchMetric()])
