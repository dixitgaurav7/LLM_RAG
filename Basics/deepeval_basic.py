from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import ExactMatchMetric

test_case = LLMTestCase(
    input="What is the capital of France?",
    actual_output="Paris",
    expected_output="Paris"
)

evaluate([test_case], metrics=[ExactMatchMetric()])


# Set Ollama model
import subprocess
subprocess.run(["deepeval", "set-ollama", "--model", "llama3.2:1b"])


# Test code with LLMs As a Judge- AnswerRelevancy

# Login DeepEval
import deepeval
deepeval.login(api_key="confident_eu_proj_bCOag6UbkUo084kbw+59FZm4Pt9jyLqkP7qvxCHD3XE=")


# AnswerRelevancy Metric Test
import subprocess
subprocess.run(["pip", "install", "ollama"])

from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from dotenv import load_dotenv 
from deepeval.evaluate import AsyncConfig
from deepeval.models import OllamaModel
import os

load_dotenv('../.env.local')

# ollama_model = OllamaModel(model="llama3.2:1b", base_url="http://localhost:11434/")
ollama_model = OllamaModel(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"))

test_case = LLMTestCase(
    input="What is the capital of France?",
    actual_output="Paris",
    expected_output="France"
)

evaluate(test_cases=[test_case],
         metrics=[AnswerRelevancyMetric(model=ollama_model)],
         async_config=AsyncConfig(run_async=False))
