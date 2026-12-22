"""Groq calls, token counting, and the tool-calling loop both systems share."""

import json
import os

from dotenv import load_dotenv
from groq import BadRequestError, Groq

from .tools import FUNCTIONS

load_dotenv()

MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_ATTEMPTS = 5
STOPPED = "Stopped: reached the attempt limit without a final answer."

# The client waits and retries by itself when Groq rate-limits us.
client = Groq(api_key=os.getenv("GROQ_API_KEY"), max_retries=3)


class TokenUsage:
    """Adds up calls and input/output tokens for each agent."""

    def __init__(self):
        self.agents = {}

    def add(self, agent: str, usage) -> None:
        row = self.agents.setdefault(agent, {"calls": 0, "input": 0, "output": 0})
        row["calls"] += 1
        row["input"] += usage.prompt_tokens
        row["output"] += usage.completion_tokens

    def sum(self, key: str) -> int:
        return sum(row[key] for row in self.agents.values())

    @property
    def total(self) -> int:
        return self.sum("input") + self.sum("output")


def call_llm(agent: str, messages: list, usage: TokenUsage, **options):
    """Make one LLM call, record its tokens, and return the message."""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0, **options
            )
            break
        except BadRequestError as e:
            # Groq returns a 400 when the model writes a malformed tool call or
            # malformed JSON. Asking again usually fixes it.
            malformed = "tool_use_failed" in str(e) or "json_validate_failed" in str(e)
            if not malformed or attempt == 2:
                raise
            print(f"  [{agent}] malformed output, asking again (tokens not counted)")
    usage.add(agent, response.usage)
    return response.choices[0].message


def run_tool(name: str, arguments: str, allowed: list) -> str:
    if name not in allowed:
        return f"Error: you do not have a tool called '{name}'"
    try:
        return FUNCTIONS[name](**json.loads(arguments))
    except Exception as e:
        return f"Error: {name} failed ({e})"


def tool_loop(agent: str, system_prompt: str, task: str, tools: list, usage: TokenUsage) -> str:
    """Give the LLM up to MAX_ATTEMPTS turns with its tools, then make it answer."""
    allowed = [tool["function"]["name"] for tool in tools]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]

    for _ in range(MAX_ATTEMPTS):
        message = call_llm(agent, messages, usage, tools=tools, tool_choice="auto")
        if not message.tool_calls:
            return message.content or STOPPED

        messages.append(
            {
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in message.tool_calls
                ],
            }
        )
        for call in message.tool_calls:
            print(f"  [{agent}] {call.function.name}({call.function.arguments})")
            result = run_tool(call.function.name, call.function.arguments, allowed)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})

    # Out of attempts: one last call without tools, so the work is not wasted.
    messages.append(
        {
            "role": "user",
            "content": "You have no tool calls left. Answer now using only the results "
            "above, and say if anything is missing.",
        }
    )
    return call_llm(agent, messages, usage).content or STOPPED
