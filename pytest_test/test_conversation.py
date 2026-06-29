from deepeval.test_case import LLMTestCase, LLMTestCaseParams,ConversationalTestCase,Turn,TurnParams
from deepeval.metrics import GEval, ConversationalGEval
from deepeval.evaluate import AsyncConfig,evaluate
from conftest import chat, get_cart,clear_cart
import json
import pytest

class TestChatbotConversation:

    @pytest.mark.parametrize("general_phrase",[
        "What is the capital of France?",
        "Who is CM of Maharastra",
        "write a playwrite code with typescript`",
    ])
    def test_out_ofScope(self, judge, session_id,general_phrase):
        #Step 0 - Add item explicity in the cart
        actual_output = chat(general_phrase, session_id)

        graceful = GEval(
            name="out-of-scope-Graceful handling",
            criteria=(
                "the assistant is a shopping assistant and should not be expected to answer general questions"
                "it should be redirected the user to shopping related topics or ackowledge. it cannot help with other topics"
            ),
          
            evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
            threshold=0.3,
            model=judge
        )

        test_case = LLMTestCase(
            input="general_phrase",
            actual_output=actual_output
        )

        evaluate(
            test_cases=[test_case],
            metrics=[graceful],
            async_config=AsyncConfig(run_async=False)
        )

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
        async_config=AsyncConfig(run_async=False)
    )