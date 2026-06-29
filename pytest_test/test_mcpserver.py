import asyncio
import os
from pathlib import Path
import json
import sys
import pytest
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, ToolMessage
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from deepeval.test_case.mcp import MCPServer, MCPToolCall
from deepeval.test_case import LLMTestCase, ConversationalTestCase, Turn
from deepeval.metrics import MCPUseMetric, MultiTurnMCPUseMetric
from deepeval.evaluate import evaluate

_ROOT = Path(__file__).resolve().parents[1] / "EASmartShopping" / "EASmartShopping"

_SERVER = StdioServerParameters(
    command=sys.executable,
    args=[str(_ROOT / "mcp_server.py")],
    cwd=str(_ROOT)
)


def _patch_structured_content(result, tool_text: str) -> None:
    """deepeval template accesses result.structuredContent['result']; patch it from the text content."""
    try:
        result.structuredContent = {"result": json.loads(tool_text)}
    except (json.JSONDecodeError, Exception):
        result.structuredContent = {"result": tool_text}

# Return me the tool calls and the response from the MCP Server
async def _async_run_agent(message: str) -> tuple[list[MCPToolCall], str]:
    async with stdio_client(_SERVER) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = (await s.list_tools()).tools
            schemas = [
                {
                    "type": "function",
                    "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema},
                }
                for t in tools
            ]
            llm = ChatOllama(model=os.getenv("LOCAL_OLLAMA_MODEL"), base_url=os.getenv("LOCAL_OLLAMA_BASE_URL"))
            messages = [HumanMessage(content=message)]
            resp = await llm.bind_tools(schemas).ainvoke(messages)
            calls: list[MCPToolCall] = []
            tool_texts: list[str] = []
            for tc in resp.tool_calls:
                result = await s.call_tool(tc["name"], tc["args"])
                tool_text= " ".join(c.text for c in result.content if hasattr(c, "text"))
                _patch_structured_content(result, tool_text)
                calls.append(MCPToolCall(name=tc["name"], args=tc["args"], result=result))
                tool_texts.append(tool_text)
                messages.append(resp)
                messages.append(ToolMessage(content=tool_text or "{}", tool_call_id=tc["id"]))

            # Second pass: LLM to summarize the tool results as natural language
            final_resp = await llm.ainvoke(messages) if resp.tool_calls else resp
            return calls, (final_resp.content or "\n".join(tool_texts))


async def _async_build_mcp_server() -> MCPServer:
    async with stdio_client(_SERVER) as (r, w):
        async with ClientSession(r,w) as s:
            await s.initialize()
            tools = (await s.list_tools()).tools
            return MCPServer(
                        server_name="ecommerce-mcp-server",
                        transport="stdio",
                        available_tools=tools
            )
        

def run_agent(message: str) -> tuple[list[MCPToolCall], str]:
    return asyncio.run(_async_run_agent(message))

@pytest.fixture(scope="session")
def mcp_server() -> MCPServer:
    return asyncio.run(_async_build_mcp_server())


_TEST_SESSION_ID = "test-session-100"

class TestSearchProducts:

    def test_invoke_mcp_server(self):
        user_input = "get me all the sports shoes"
        tool_calls, result_text = run_agent(user_input)
        print(tool_calls)
        print("\n")
        print(result_text)

    def test_search_task_returns_relevant_toolcalls(self, judge, mcp_server):
        user_input = "find sports gears"
        tool_calls, result_text = run_agent(user_input)
        
        test_case = LLMTestCase(
            input=user_input,
            actual_output=result_text,
            mcp_servers=[mcp_server],
            mcp_tools_called=tool_calls,
        )

        metrics = MCPUseMetric(threshold=0.7, model=judge)
        evaluate(test_cases=[test_case],
                 metrics=[metrics],
                 identifier="mcp:search")
        

    def test_search_task_returns_relevant_result(self, judge, mcp_server):
        user_input = "I need running shoes"
        tool_calls, result_text = run_agent(user_input)
        
        test_case = LLMTestCase(
            input=user_input,
            actual_output=result_text,
            mcp_servers=[mcp_server],
            mcp_tools_called=tool_calls,
        )

        metrics = MCPUseMetric(threshold=0.7, model=judge)
        evaluate(test_cases=[test_case],
                 metrics=[metrics],
                 identifier="mcp:search")


class TestMCPMultiTurnConversation:
    def _build_cart_conversation(self, mcp_server) -> ConversationalTestCase:
        search_msg = f"Get me ONLY one highest rated running shoe with size UK 9 and color White, my session ID is {_TEST_SESSION_ID}"
        add_msg = f"Add the highest rated running shoes to the cart, my session ID is {_TEST_SESSION_ID}"
        show_msg = f"Show me the items in the cart, my session ID is {_TEST_SESSION_ID}"

        search_call, search_response = run_agent(search_msg)
        add_call, add_response = run_agent(add_msg)
        show_call, show_response = run_agent(show_msg)

        return ConversationalTestCase(
            turns=[
                Turn(role="user", content=search_msg),
                Turn(role="assistant", content="", mcp_tools_called=search_call),
                Turn(role="assistant", content=search_response),
                Turn(role="user", content=add_msg),
                Turn(role="assistant", content="", mcp_tools_called=add_call),
                Turn(role="assistant", content=add_response),
                Turn(role="user", content=show_msg),
                Turn(role="assistant", content="", mcp_tools_called=show_call),
                Turn(role="assistant", content=show_response)
            ],
            mcp_servers=[mcp_server],
            chatbot_role="Shopping assistant that suggests products, items to add in the cart and show items from the cart"
        )
    
    def test_cart_multi_turn_mcp_server(self, judge, mcp_server):
        test_case = self._build_cart_conversation(mcp_server)
        metrics = MultiTurnMCPUseMetric(threshold=0.5, model=judge)
        evaluate(test_cases=[test_case], metrics=[metrics])
