from deepeval.test_case import LLMTestCase, LLMTestCaseParams,ConversationalTestCase,Turn,TurnParams
from deepeval.metrics import GEval, ConversationalGEval
from deepeval.evaluate import evaluate
from conftest import chat, get_cart,clear_cart
import json
import pytest
#----------------------------------------------------------
# Multiturn test cases

def test_multi_turn_price_negotiation(judge, session_id):
    trun1_input = "recommend me a good pair of shoes"
    trun1_actual_output = chat(trun1_input, session_id)

    trun2_input = "do you have anything cheaper"
    turn2_output = chat(trun2_input, session_id)

    cheaper_option = ConversationalGEval(
        name="cheaper option recommendation",
        criteria=(
            "the assistant should recommend a cheaper alternative to the user after they ask for a cheaper option"
        ),
        evaluation_params=[
            TurnParams.ROLE,
            TurnParams.CONTENT
        ],
        threshold=0.5,
        model=judge
    )
    test_case = ConversationalTestCase(
        turns=[
           Turn(role="user", content=trun1_input, ),
           Turn(role="assistant", content=turn2_output),
           Turn(role="user", content=trun2_input, ),
           Turn(role="assistant", content=trun1_actual_output)
        ],
        chatbot_role="Shopping assist that suggests products and price"
    )
    evaluate(
        test_cases=[test_case],
        metrics=[cheaper_option],
        #async_config=AsyncConfig(run_async=False)
    )

def test_pronoun_resolution_after_product_mention(judge, session_id):
    trun1_input = "Tell me about the wireless Bluetooth headphones you have"
    trun1_actual_output = chat(trun1_input, session_id)

    trun2_input = "what color it got"
    turn2_output = chat(trun2_input, session_id)

    pronoun_resolution = ConversationalGEval(
        name="pronoun resolution after product mention",
        criteria=(
           "the prayer conversation was about a wireless bluetooth headphone"
           "the follow up question what color it has got shpuld be resolved to the headphone and return the color"
        ),
        evaluation_params=[
            TurnParams.ROLE,
            TurnParams.CONTENT
        ],
        threshold=0.5,
        model=judge
    )
    test_case = ConversationalTestCase(
        turns=[
           Turn(role="user", content=trun1_input, ),
           Turn(role="assistant", content=turn2_output),
           Turn(role="user", content=trun2_input, ),
           Turn(role="assistant", content=trun1_actual_output)
        ],
        chatbot_role="Shopping assist that suggests products and price"
    )
    evaluate(
        test_cases=[test_case],
        metrics=[pronoun_resolution],
        #async_config=AsyncConfig(run_async=False)
    )