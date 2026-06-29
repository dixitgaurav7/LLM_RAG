from deepeval import evaluate
from deepeval.metrics import PatternMatchMetric
from deepeval.test_case import LLMTestCase

# Pattern: expects a valid email format
metric = PatternMatchMetric(
    pattern=r"^[\w\.-]+@[\w\.-]+\.\w+$",
    ignore_case=False,
    threshold=1.0,
    verbose_mode=True
)


def test_pattern_match_metric():
    test_case = LLMTestCase(
        input="Generate a valid email address.",
        actual_output="example.user@domain.com"
    )

    evaluate(test_cases=[test_case], metrics=[metric])
