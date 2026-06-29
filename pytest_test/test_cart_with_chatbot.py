from deepeval.test_case import LLMTestCase, LLMTestCaseParams;
from deepeval.metrics import GEval; 
from deepeval.evaluate import AsyncConfig,evaluate
from conftest import chat, get_cart,clear_cart
import json
import pytest

class TestCartClearAwareness:
    @pytest.mark.parametrize("clear_phrase",[
        "clear my cart",
        "empty my shopping cart",
        "remove all items from my cart",
    ])
    def test_clear_cart_via_chat(self, judge, session_id,clear_phrase):
        #Step 0 - Add item explicity in the cart
        chat("add two DDR5 RAM 16GB with 4800Mhz", session_id)

        #Step 1 - Clear the cart
        chat(clear_phrase, session_id)


        cart_item = get_cart(session_id)

        cart_actual_output = json.dumps(cart_item, indent=2)

        cart_count_correctness = GEval(
            name="Cart count correctness",
            criteria=(
                "evaluate whether the items in the cart is empty and fully removed as requested by user"
            ),
            evaluation_steps=[
                "check the total quantity of items in the cart is zero"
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

#----------------------------------------------------------
#Test 2:-

class TestCartUpdate:
    @pytest.mark.parametrize("item_to_add,item_detail",[
        ("add running shoes to cart","XT Trail running shoes"),
        ("add two DDR5 RAM 16GB with 4800Mhz","Corrsair"),
        ("add wireless mouse","Logitech MX Master 3"),
    ])
    @pytest.mark.parametrize("update_item", [
        "Change the quantity",
        "Update the quantity",
        "make it",
        "lower to",
        "want only",
        "Just"
    ])
    def test_clear_cart_via_chat(self, judge, session_id, item_to_add, item_detail, update_item):
        clear_cart(session_id=session_id)
        #Step 0 - Add item
        update_prompt = f"{update_item} of {item_detail} to 1"
        chat(update_prompt, session_id)
        #chat(item_to_add, session_id)

        #Step 1 - Clear the cart
        chat(update_prompt, session_id)


        cart_item = get_cart(session_id)

        cart_actual_output = json.dumps(cart_item, indent=2)

        cart_count_correctness = GEval(
            name="Cart count correctness",
            criteria=(
                f"evaluate whether the item in the cart matches the item {item_detail} as requested by user"
                "Also verify that the quantity in the cart matches the requested count"
            ),
            evaluation_steps=[
                "check the total quantity of items in the cart is item is equal to requested quantity to 1"
            ],
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.5,
            model=judge
        )

        test_case = LLMTestCase(
            input=update_prompt,
            actual_output=cart_actual_output
        )

        evaluate(
            test_cases=[test_case],
            metrics=[cart_count_correctness],
            async_config=AsyncConfig(run_async=False)
        )
