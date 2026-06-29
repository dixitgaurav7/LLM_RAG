from deepeval.test_case import LLMTestCase, LLMTestCaseParams;
from deepeval.metrics import GEval; 
from deepeval.evaluate import AsyncConfig,evaluate
from conftest import chat, get_cart
import json


def test_addcart(judge, session_id):

    session = session_id
    chat_response = chat("Checkout the AeroStride Pro Running Shoes",session)
    cart_item = get_cart(session)

    cart_actual_output = json.dumps(cart_item, indent=2)

    confirmation = GEval(
        name="Checkout the AeroStride Pro Running Shoes",
        criteria=(
            "the assistant should confirm that the item was added to the cart or not if not"
            "or ask the user to select the options like size color, etc. required"
            "score high for clear confirmation or option prompt or low for ignoring the request"
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.5,
        model=judge
    )

    cart_correctness = GEval(
        name = "Cart Item Correctness",
        criteria=(
            "evaluate whether the items in the cart corresponds to the AeroStride Pro Running Shoes"
            "as requested by user and score high, if the card contains item and low, if it does not"
            ),
        evaluation_steps=[
            "check that the card contains at least one item",
            "check whether the product name or description refers to AeroStride Pro Running Shoes"
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=0.5,
        model=judge
    )


    test_case1 = LLMTestCase(
        input="Checkout the AeroStride Pro Running Shoes",
        actual_output=chat_response
    )

    test_case2 = LLMTestCase(
        input="Checkout the AeroStride Pro Running Shoes",
        actual_output=cart_actual_output
    )


    evaluate(test_cases =[test_case1, test_case2], 
            metrics = [confirmation, cart_correctness],
            async_config=AsyncConfig(run_async=False)
    )

class TestCartAwareness:
    def test_cart_count(self, judge, session_id):
        chat_response = chat("add two DDR5 RAM 16GB with 4800Mhz", session_id)
        cart_item = get_cart(session_id)

        cart_actual_output = json.dumps(cart_item, indent=2)

        cart_count_correctness = GEval(
            name="Cart count correctness",
            criteria=(
                "evaluate whether the item in the cart matches the item DDR5 RAM 16GB with 4800Mhz"
                "Also verify that the quantity in the cart matches the requested count"
            ),
            evaluation_steps=[
                "check whether the product name or description refers to DDR5 RAM 16GB with 4800Mhz",
                "check the total quantity in the cart"
            ],
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.5,
            model=judge
        )

        test_case = LLMTestCase(
            input="add two DDR5 RAM 16GB with 4800Mhz",
            actual_output=cart_actual_output
        )

        evaluate(
            test_cases=[test_case],
            metrics=[cart_count_correctness],
            async_config=AsyncConfig(run_async=False)
        )
