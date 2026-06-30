# Converted from buildingblocks/deepeval_buildingblocks.ipynb
# NOTE: This is a literal translation of the notebook cells into a linear Python script.
# Some notebook-specific commands (magics like %pip or shell commands starting with !)
# are left as comments. Adjust or run them manually if needed.

# -----------------------
# Using Actual LLMs output for Actual output in LLMTestCase of DeepEval
# -----------------------

from langchain_ollama import ChatOllama
import os
from dotenv import load_dotenv

# Load environment variables from relative .env.local used in the notebook
load_dotenv('../.env.local')

# This is the simple LLMs Application to do inferencing
llm = ChatOllama(
    base_url=os.getenv("LOCAL_OLLAMA_BASE_URL"),
    model=os.getenv("LOCAL_OLLAMA_MODEL"),
    temperature=0.7,
    reasoning=False
)


# Example invocations (from notebook). Uncomment to run.
# print(llm.invoke("What is Capital of France"))
# print(llm.invoke("What is Capital of France"))

# -----------------------
# Login DeepEval
# -----------------------

# The notebook used deepeval and logged in with an API key inline.
# Keep in mind embedding API keys directly in code can be sensitive.
# Replace with environment variable or a secure secret store in production.
import deepeval

# Example from notebook (contains an inline API key). Consider setting via env var instead.
# deepeval.login(api_key="confident_eu_proj_bCOag6UbkUo084kbw+59FZm4Pt9jyLqkP7qvxCHD3XE=")
# If you prefer to log in programmatically, use:
# deepeval.login(api_key=os.getenv("DEEPEVAL_API_KEY"))

# The notebook ran a shell command to set ollama model for deepeval:
# !deepeval set-ollama --model llama3.2:1b
# You can run the above in a shell if desired.

# -----------------------
# Preparing to evaluate with deepeval and OllamaModel
# -----------------------

# Notebook had a pip magic:
# %pip install ollama
# If required, run: pip install ollama

from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.evaluate import AsyncConfig
from deepeval.models import OllamaModel

# load env again if needed
load_dotenv('../.env.local')

# Construct OllamaModel used by deepeval evaluation metrics
ollama_model = OllamaModel(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL")
)

# Create example test cases using actual llm.invoke to set expected_output from an LLM call
test_case1 = LLMTestCase(
    input="What is the capital of France?",
    actual_output="The Capital of France is Paris",
    expected_output=llm.invoke("What is the capital of France?").content
)

test_case2 = LLMTestCase(
    input="Who is the president of The United States",
    actual_output="The President of The United States is Joe Biden",
    expected_output=llm.invoke("Who is the president of The United States").content
)

# Run evaluation (synchronous as in notebook)
# evaluate(test_cases=[test_case1, test_case2],
#          metrics=[AnswerRelevancyMetric(model=ollama_model)],
#          async_config=AsyncConfig(run_async=False))

# -----------------------
# Data Sets
# -----------------------

# %pip install ollama   # pip install if needed

from deepeval.dataset import EvaluationDataset

load_dotenv('../.env.local')

ollama_model = OllamaModel(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL")
)

# Re-create the two test cases again (as in notebook)
test_case1 = LLMTestCase(
    input="What is the capital of France?",
    actual_output="The Capital of France is Paris",
    expected_output=llm.invoke("What is the capital of France?").content
)

test_case2 = LLMTestCase(
    input="Who is the president of The United States",
    actual_output="The President of The United States is Joe Biden",
    expected_output=llm.invoke("Who is the president of The United States").content
)

dataset = EvaluationDataset()
dataset.add_test_case(test_case1)
dataset.add_test_case(test_case2)

# Evaluate dataset.test_cases if desired
# evaluate(test_cases=dataset.test_cases,
#          metrics=[AnswerRelevancyMetric(model=ollama_model)],
#          async_config=AsyncConfig(run_async=False))

# -----------------------
# Creating Goldens
# -----------------------

from deepeval.dataset import Golden

# Example golden item from notebook (note: the original notebook had adjacent string literals,
# which Python concatenates; here they are provided as a single list item)
golden = Golden(
    input="What is the capital of France?",
    actual_output="The Capital of France is Paris",
    context=[
        "The question is asking for the capital city of France, which is a well-known fact.",
        "The expected answer should be concise and directly address the question without any additional information."
    ]
)

dataset = EvaluationDataset()
dataset.add_golden(golden)

# View dataset
# print(dataset)

# -----------------------
# Building a small goldens list from test_data
# -----------------------

test_data = [
    {
        "input": "Who is the current president of the united states of America",
        "expected_output": "Donald Trump",
    },
    {
        "input": "Who introduce the GPT Model",
        "expected_output": "OPen AI"
    }
]

goldens = []

for data in test_data:
    golden = Golden(
        input=data["input"],
        expected_output=data["expected_output"],
        context=[
            f"The question is asking for the answer to the question: '{data['input']}'. The expected answer should be concise and directly address the question without any additional information."
        ]
    )
    goldens.append(golden)

dataset = EvaluationDataset(goldens=goldens)

# print(dataset)

# -----------------------
# Pushing and pulling dataset (not run here)
# -----------------------

# The notebook pushed the dataset to Confident AI with:
# dataset.push(alias="FirstDataSet")
# And pulled it back with:
# cloud_dataset = EvaluationDataset()
# cloud_dataset.pull(alias="FirstDataSet")
# print(cloud_dataset)

# -----------------------
# Creating Large Adversarial Golden Dataset
# -----------------------

import json

dataset = EvaluationDataset()

# This expects a dev.json existing in the parent directory (as in the notebook)
# with the SQuAD-like structure: data -> articles -> paragraphs -> qas -> answers
dev_json_path = '../dev.json'
if os.path.exists(dev_json_path):
    with open(dev_json_path, 'r') as f:
        data = json.load(f)

    for article in data.get('data', []):
        for para in article.get('paragraphs', []):
            context = para.get('context')
            for qa in para.get('qas', []):
                expected_output = qa['answers'][0]['text'] if qa.get('answers') else None
                dataset.add_golden(Golden(
                    input=qa.get('question'),
                    expected_output=expected_output,
                    context=[context]
                ))

    print(f"Loaded {len(dataset.goldens)} golden from dev.json")
else:
    print(f"dev.json not found at {dev_json_path}; skipping loading large adversarial golden dataset.")

# Example access to the first golden (if present)
if dataset.goldens:
    # print(dataset.goldens[0])
    pass

# The notebook pushed this dataset with:
# dataset.push('adversalnetworkdataset')

# -----------------------
# Convert Golden to test case
# -----------------------

from langchain_core.messages import SystemMessage, HumanMessage

# Clear existing test cases
dataset.test_cases.clear()

# Convert first 10 goldens into test cases by calling llm with a system message + user question
for golden_item in dataset.goldens[:10]:
    context_text = "\n\n".join(golden_item.context) if golden_item.context else ""
    messages = [
        SystemMessage(content=f"Use the following context to answer the question:\n\n{context_text}"),
        HumanMessage(content=golden_item.input)
    ]

    # Note: llm.invoke accepts either a string or messages depending on model wrapper;
    # in the notebook they used llm.invoke(messages)
    actual_output = llm.invoke(messages).content

    testcase = LLMTestCase(
        input=golden_item.input,
        expected_output=golden_item.expected_output,
        context=golden_item.context,
        actual_output=actual_output
    )

    dataset.add_test_case(testcase)

# Show test_cases or run evaluation if desired:
# print(dataset.test_cases)

# Run evaluation (as in notebook)
# evaluate(test_cases=dataset.test_cases,
#          metrics=[AnswerRelevancyMetric(model=ollama_model)],
#          async_config=AsyncConfig(run_async=False))
