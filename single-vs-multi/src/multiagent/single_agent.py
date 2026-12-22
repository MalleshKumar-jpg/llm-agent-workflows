"""System 1: one LLM with both tools."""

from .llm import MAX_ATTEMPTS, TokenUsage, tool_loop
from .tools import CALCULATOR_TOOL, SEARCH_TOOL

SYSTEM_PROMPT = f"""You are a helpful assistant with two tools.
- Use web_search for facts and current information.
- Use calculator for all arithmetic. Never do maths in your head.
You have at most {MAX_ATTEMPTS} turns with tools. Answer as soon as you have what you need.
Make several tool calls in one reply when they do not depend on each other."""


def ask_llm(question: str, usage: TokenUsage) -> str:
    return tool_loop("single", SYSTEM_PROMPT, question, [SEARCH_TOOL, CALCULATOR_TOOL], usage)
