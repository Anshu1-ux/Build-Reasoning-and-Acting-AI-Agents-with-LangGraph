"""
ReAct Agent built with LangGraph.

Consolidated, runnable version of the agent developed in the notebook
`notebooks/react_langgraph_agent.ipynb`. It wires together:

  - search_tool            -> Tavily web search
  - recommend_clothing      -> simple rule-based clothing advice
  - calculator_tool         -> safe AST-based math evaluation
  - news_summarizer_tool    -> LLM-based news summarizer

into a LangGraph state graph implementing the ReAct
(Reason -> Act -> Observe -> ...) loop.

Requires the environment variables:
  - OPENAI_API_KEY
  - TAVILY_API_KEY

Usage:
    python src/react_agent.py "What's the weather like in Zurich, and what should I wear?"
"""

from __future__ import annotations

import ast
import json
import math
import operator
import os
import sys
from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------

_tavily_search = TavilySearchResults()


@tool
def search_tool(query: str):
    """
    Search the web for information using the Tavily API.

    :param query: The search query string
    :return: Search results related to the query
    """
    return _tavily_search.invoke(query)


@tool
def recommend_clothing(weather: str) -> str:
    """
    Returns a clothing recommendation based on the provided weather description.

    :param weather: A brief description of the weather (e.g., "Overcast, 64.9F")
    :return: A string with clothing recommendations suitable for the weather
    """
    weather = weather.lower()
    if "snow" in weather or "freezing" in weather:
        return "Wear a heavy coat, gloves, and boots."
    elif "rain" in weather or "wet" in weather:
        return "Bring a raincoat and waterproof shoes."
    elif "hot" in weather or "85" in weather:
        return "T-shirt, shorts, and sunscreen recommended."
    elif "cold" in weather or "50" in weather:
        return "Wear a warm jacket or sweater."
    else:
        return "A light jacket should be fine."


# Supported operators for AST-based safe evaluation
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

_ALLOWED_FUNCS = {"sqrt", "sin", "cos", "tan", "log", "exp", "floor", "ceil"}


def _eval_node(node):
    if isinstance(node, ast.Constant):
        return node.value
    elif isinstance(node, ast.BinOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op(_eval_node(node.left), _eval_node(node.right))
    elif isinstance(node, ast.UnaryOp):
        op = _OPERATORS.get(type(node.op))
        if op is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    elif isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            func = getattr(math, node.func.id)
            args = [_eval_node(arg) for arg in node.args]
            return func(*args)
        raise ValueError(f"Unsupported function call: {ast.dump(node.func)}")
    else:
        raise TypeError(f"Unsupported expression node: {ast.dump(node)}")


@tool
def calculator_tool(expression: str) -> str:
    """
    Safely evaluate mathematical expressions (no `eval` of arbitrary code).

    :param expression: A mathematical expression as a string (e.g., "0.15 * 250 + sqrt(144)")
    :return: The result of the calculation
    """
    clean_expr = expression.replace("^", "**").strip()
    try:
        parsed = ast.parse(clean_expr, mode="eval")
        return str(_eval_node(parsed.body))
    except Exception as exc:
        return f"Error evaluating expression: {exc}"


def _build_news_summarizer_tool(model: ChatOpenAI):
    @tool
    def news_summarizer_tool(news_content: str) -> str:
        """
        Takes news content and creates a structured summary extracting
        the headline, date, and main points.

        :param news_content: Raw text or snippets of news articles
        :return: A structured, readable summary
        """
        prompt = [
            SystemMessage(
                content=(
                    "You are an expert news summarizer. Given news content, extract and "
                    "format the top articles with:\n"
                    "1. Headline\n"
                    "2. Date (if available)\n"
                    "3. Main Points (bullet points)"
                )
            ),
            HumanMessage(content=f"Summarize the following news articles:\n\n{news_content}"),
        ]
        response = model.invoke(prompt)
        return response.content

    return news_summarizer_tool


# --------------------------------------------------------------------------
# Agent state
# --------------------------------------------------------------------------

class AgentState(TypedDict):
    """The state of the agent: an accumulating list of messages."""

    messages: Annotated[Sequence[BaseMessage], add_messages]


SYSTEM_PROMPT = """
You are a helpful AI assistant that thinks step-by-step and uses tools when needed.

When responding to queries:
1. First, think about what information you need
2. Use available tools if you need current data or specific capabilities
3. Provide clear, helpful responses based on your reasoning and any tool results

Always explain your thinking process to help users understand your approach.
"""


def build_graph(model_name: str = "gpt-4o-mini"):
    """Assemble the LangGraph ReAct agent and return the compiled graph."""

    model = ChatOpenAI(model=model_name)

    tools = [
        search_tool,
        recommend_clothing,
        calculator_tool,
        _build_news_summarizer_tool(model),
    ]
    tools_by_name = {t.name: t for t in tools}

    chat_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="scratch_pad"),
        ]
    )
    model_react = chat_prompt | model.bind_tools(tools)

    def call_model(state: AgentState):
        response = model_react.invoke({"scratch_pad": state["messages"]})
        return {"messages": [response]}

    def call_tool(state: AgentState):
        last_message = state["messages"][-1]
        tool_messages = []
        for tool_call in last_message.tool_calls:
            tool_result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
            tool_messages.append(
                ToolMessage(
                    content=json.dumps(tool_result) if not isinstance(tool_result, str) else tool_result,
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"],
                )
            )
        return {"messages": tool_messages}

    def should_continue(state: AgentState):
        last_message = state["messages"][-1]
        if getattr(last_message, "tool_calls", None):
            return "tools"
        return END

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", call_tool)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", should_continue, ["tools", END])
    workflow.add_edge("tools", "agent")

    return workflow.compile()


def print_stream(stream):
    """Pretty-print each step of a graph stream."""
    for step in stream:
        message = step["messages"][-1]
        if isinstance(message, tuple):
            print(message)
        else:
            message.pretty_print()


def main():
    if "OPENAI_API_KEY" not in os.environ:
        sys.exit("Set the OPENAI_API_KEY environment variable before running.")
    if "TAVILY_API_KEY" not in os.environ:
        sys.exit("Set the TAVILY_API_KEY environment variable before running.")

    query = " ".join(sys.argv[1:]) or (
        "What's the weather like in Zurich, and what should I wear based on the temperature?"
    )

    graph = build_graph()
    inputs = {"messages": [HumanMessage(content=query)]}
    print_stream(graph.stream(inputs, stream_mode="values"))


if __name__ == "__main__":
    main()
