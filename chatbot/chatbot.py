# ## Using Actual LLMs output for Actual output in LLMTestCase of DeepEval

from langchain_ollama import ChatOllama
import os
from dotenv import load_dotenv
load_dotenv('../.env.local')

# This is the simple LLMs Application to do inferencing
llm = ChatOllama(
    base_url=os.getenv("LOCAL_OLLAMA_BASE_URL"),
    model=os.getenv("LOCAL_OLLAMA_MODEL"),
    temperature=0.7,
    reasoning=False
)

# ## Login DeepEval

import deepeval
deepeval.login(api_key="confident_eu_proj_bCOag6UbkUo084kbw+59FZm4Pt9jyLqkP7qvxCHD3XE=")

# !deepeval set-ollama --model llama3.2:1b

# ### Application Chat Mode Interface

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")
import requests
import json

def chat(message: str, session_id: str) -> str:
    """
    Call the streaming chat endpoint and collect the full assistant response.
    Returns the concatenated text content.
    """
    resp = requests.post(
        f"{BACKEND_URL}/api/chat/stream",
        json={"message": message, "session_id": session_id},
        stream=True,
        timeout=120,
    )
    resp.raise_for_status()

    full_text = ""
    for line in resp.iter_lines():
        if not line:
            continue
        decoded = line.decode("utf-8") if isinstance(line, bytes) else line
        if not decoded.startswith("data: "):
            continue
        payload = decoded[6:].strip()
        if not payload:
            continue
        try:
            data = json.loads(payload)
            if data.get("type") == "chunk":
                full_text += data.get("content", "")
        except json.JSONDecodeError:
            pass
    return full_text.strip()

# ## Session ID creation

import uuid

def new_session() -> str:
    return f"test_{uuid.uuid4().hex[:12]}"

# Create a new session
session = new_session()

print(f"Session ID: {session}")

# Test chat with the session
response = chat("add trail running shoes size UK 9 color black/white to my cart", session)
print(response)

# ## Get the cart and its response

def get_cart(session_id: str) -> dict:
    resp = requests.get(f"{BACKEND_URL}/api/cart/{session_id}", timeout=10)
    return resp.json()

cart_response = get_cart(session)
print(cart_response)

# #### Testing Chat bot with deepeval

# %pip install ollama

from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval import evaluate
from deepeval.metrics import GEval
from dotenv import load_dotenv 
from deepeval.evaluate import AsyncConfig
from deepeval.models import OllamaModel

load_dotenv('../.env.local')

#ollama_model= OllamaModel(model="llama3.2:1b",base_url="http://localhost:11434/")
ollama_model = OllamaModel(
    model=os.getenv("OLLAMA_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"))

session = new_session()
chat_response = chat("add trail running shoes size UK 9 color black/white to my cart", session)
cart_item = get_cart(session)

cart_actual_output = json.dumps(cart_item, indent=2)

confirmation = GEval(
    name="Add to Cart Confirmation",
    criteria=(
        "the assistant should confirm that the item was added to the cart or not if not"
        "or ask the user to select the options like size color, etc. required"
        "score high for clear confirmation or option prompt or low for ignoring the request"
    ),
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.5,
    model=ollama_model
)

cart_correctness = GEval(
    name="Cart Item Correctness",
    criteria=(
        "evaluate whether the items in the cart corresponds to the trail running shoes"
        "as requested by user and score high, if the card contains item and low, if it does not"
    ),
    evaluation_steps=[
        "check that the card contains at least one item",
        "check whether the product name or description refers to trial running shoes"
    ],
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.5,
    model=ollama_model
)

test_case1 = LLMTestCase(
    input="add trail running shoes size UK 9 color black/white to my cart",
    actual_output=chat_response
)

test_case2 = LLMTestCase(
    input="add trail running shoes size UK 9 color black/white to my cart",
    actual_output=cart_actual_output
)

evaluate(test_cases=[test_case1, test_case2], 
         metrics=[confirmation, cart_correctness],
         async_config=AsyncConfig(run_async=False)
)
