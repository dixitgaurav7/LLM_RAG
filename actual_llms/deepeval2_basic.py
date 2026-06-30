#!/usr/bin/env python3
# Converted from actual_llms/deepeval2_basic.ipynb
# NOTE: The original notebook included an inline API key. For safety this script
# reads the DeepEval API key from the environment variable DEEPEVAL_API_KEY.
# Do NOT commit real secrets to git.

from dotenv import load_dotenv
import os
import subprocess

# --- Basic Exact Match example using deepeval ---
try:
    from deepeval.test_case import LLMTestCase
    from deepeval import evaluate
    from deepeval.metrics import ExactMatchMetric
except Exception:
    # If deepeval is not installed, you can install it with pip:
    # pip install deepeval
    raise

def run_exact_match_example():
    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="Paris",
        expected_output="Paris"
    )

    result = evaluate([test_case], metrics=[ExactMatchMetric()])
    print("Exact match evaluation result:", result)


# --- Optional: configure deepeval's ollama model via CLI (uncomment to run) ---
def set_ollama_model_cli(model_name="llama3.2:1b"):
    # Equivalent to the notebook cell: "!deepeval set-ollama --model llama3.2:1b"
    cmd = ["deepeval", "set-ollama", "--model", model_name]
    print("Running CLI:", " ".join(cmd))
    subprocess.run(cmd, check=False)


# --- Login to DeepEval (reads key from env var) ---
def deepeval_login():
    import deepeval

    key = os.getenv("DEEPEVAL_API_KEY")
    if not key:
        # The notebook used a literal key; for safety we require an env var.
        print("WARNING: DEEPEVAL_API_KEY not set in environment. Skipping deepeval.login().")
        return

    deepeval.login(api_key=key)
    print("Logged in to DeepEval.")


# --- Use a local Ollama model via langchain_ollama (example) ---
def run_ollama_invoke_example():
    try:
        from langchain_ollama import ChatOllama
    except Exception:
        print("langchain_ollama not installed. Install with: pip install langchain-ollama")
        return

    # load environment variables from .env.local if present
    # The notebook used load_dotenv(".env.local")
    load_dotenv(".env.local")

    model = os.getenv("LOCAL_OLLAMA_MODEL")
    base_url = os.getenv("LOCAL_OLLAMA_BASE_URL", "http://localhost:11434")

    if not model:
        print("LOCAL_OLLAMA_MODEL not set; set it in .env.local or environment to invoke the model.")
        return

    llm = ChatOllama(
        base_url=base_url,
        model=model,
        temperature=0.7,
        reasoning=False,
    )

    # Example invoke
    resp = llm.invoke("What is the capital of France?")
    # resp may be an object depending on the library; using .content like in the notebook
    content = getattr(resp, "content", resp)
    print("LLM invoke result:", content)


# --- Full evaluation using OllamaModel + AnswerRelevancyMetric (synchronous) ---
def run_deepeval_with_ollama():
    # NOTE: the notebook used %pip install ollama and other imports.
    # Make sure required packages (ollama, deepeval, langchain_ollama) are installed.
    from deepeval.test_case import LLMTestCase
    from deepeval import evaluate
    from deepeval.metrics import AnswerRelevancyMetric
    from deepeval.evaluate import AsyncConfig
    from deepeval.models import OllamaModel

    # Load dotenv from parent directory as the notebook did
    load_dotenv('../.env.local')

    # Use environment variables for Ollama model/base URL
    ollama_model = OllamaModel(
        model=os.getenv("OLLAMA_MODEL"),
        base_url=os.getenv("OLLAMA_BASE_URL")
    )

    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="Paris",
        # The notebook had expected_output="France" (likely a mistake).
        # Keep as in notebook, but you may want to change to "Paris".
        expected_output="France"
    )

    result = evaluate(
        test_cases=[test_case],
        metrics=[AnswerRelevancyMetric(model=ollama_model)],
        async_config=AsyncConfig(run_async=False)
    )

    print("DeepEval + Ollama evaluation result:", result)


def main():
    # Run the simple exact match example
    run_exact_match_example()

    # If you want to run the CLI line from the notebook, uncomment:
    # set_ollama_model_cli("llama3.2:1b")

    # Login (requires DEEPEVAL_API_KEY in env)
    deepeval_login()

    # Example: invoke local Ollama model (requires LOCAL_OLLAMA_MODEL env)
    run_ollama_invoke_example()

    # Run the AnswerRelevancyMetric example (requires OLLAMA_MODEL and OLLAMA_BASE_URL env)
    run_deepeval_with_ollama()


if __name__ == "__main__":
    main()
