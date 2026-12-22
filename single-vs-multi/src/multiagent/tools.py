"""The two tools: web search (Tavily) and a calculator."""

import ast
import operator
import os
from functools import lru_cache

from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))


# Cached so that the same search gives both systems the same result.
@lru_cache(maxsize=None)
def web_search(query: str) -> str:
    response = tavily_client.search(query=query, include_answer=True, max_results=3)
    sources = [
        f"- {r['title']}: {r['content'][:300]} ({r['url']})"
        for r in response.get("results", [])
    ]
    return f"Answer: {response.get('answer') or ''}\n\nSources:\n" + "\n".join(sources)


OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _evaluate(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
        return OPERATORS[type(node.op)](_evaluate(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate arithmetic without eval(), so the LLM cannot run arbitrary code."""
    try:
        tree = ast.parse(expression.replace(",", "").strip(), mode="eval")
        return str(_evaluate(tree.body))
    except Exception as e:
        return f"Error: could not evaluate '{expression}' ({e})"


def _schema(name: str, description: str, parameter: str, example: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {parameter: {"type": "string", "description": example}},
                "required": [parameter],
            },
        },
    }


FUNCTIONS = {"web_search": web_search, "calculator": calculator}

SEARCH_TOOL = _schema(
    "web_search",
    "Search the web for current or factual information.",
    "query",
    "The search query, e.g. 'current population of France'",
)
CALCULATOR_TOOL = _schema(
    "calculator",
    "Evaluate a math expression using +, -, *, /, //, %, ** and parentheses.",
    "expression",
    "The expression, e.g. '(15+5)/4'",
)
