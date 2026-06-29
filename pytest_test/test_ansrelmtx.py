from deepeval.test_case import LLMTestCase;
from deepeval import evaluate;
from deepeval.metrics import AnswerRelevancyMetric;
from dotenv import load_dotenv 

load_dotenv('../.env.local')

def test_answer_relevancy_metric():
    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="Paris",
        expected_output="Paris"
    )

    evaluate([test_case], metrics=[AnswerRelevancyMetric()])
