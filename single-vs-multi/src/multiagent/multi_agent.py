"""System 2: a manager LLM that delegates to a search LLM and a maths LLM."""

import json
from pathlib import Path

from .llm import MAX_ATTEMPTS, STOPPED, TokenUsage, call_llm, tool_loop
from .tools import CALCULATOR_TOOL, SEARCH_TOOL

NOTES_FILE = Path(__file__).resolve().parents[2] / "notes.md"

MANAGER_PROMPT = """You are a manager. You cannot search or calculate yourself.
Each turn, read the question and the notes, then choose the next step:
- "ask_search": a helper that searches the web for facts.
- "ask_maths_llm": a helper that does arithmetic.
- "finish": the notes already contain everything needed to answer.

Helpers cannot see the question, the notes or each other. Put every number and
detail they need in the task. Ask for everything a helper can do now in one task.
Only use facts and numbers that are in the notes.

Reply with JSON only:
{"next": "ask_search" | "ask_maths_llm" | "finish",
 "task": "instructions for the helper, empty when finishing",
 "answer": "the final answer for the user, empty unless finishing"}"""

SEARCH_PROMPT = f"""You are a search assistant. Use web_search to find the facts you are asked for.
You have at most {MAX_ATTEMPTS} turns with tools. Answer as soon as you have what you need.
One good source per fact is enough: do not repeat a search to double-check it.
Reply briefly with the facts, their dates and their sources. Do not do calculations."""

MATHS_PROMPT = f"""You are a maths assistant. Use calculator for all arithmetic, never your head.
You have at most {MAX_ATTEMPTS} turns with tools. Answer as soon as you have what you need.
Make several calculator calls in one reply when they do not depend on each other.
Reply briefly with each result."""


def ask_manager_llm(question: str, attempts_left: int, usage: TokenUsage) -> dict:
    notes = NOTES_FILE.read_text(encoding="utf-8") or "(empty)"
    content = f"Question:\n{question}\n\nNotes:\n{notes}\n\nTurns left: {attempts_left}"
    if attempts_left == 1:
        content += '\nThis is your last turn, so you must choose "finish".'
    message = call_llm(
        "manager",
        [
            {"role": "system", "content": MANAGER_PROMPT},
            {"role": "user", "content": content},
        ],
        usage,
        response_format={"type": "json_object"},
    )
    return json.loads(message.content)


def ask_search(task: str, usage: TokenUsage) -> str:
    return tool_loop("search", SEARCH_PROMPT, task, [SEARCH_TOOL], usage)


def ask_maths_llm(task: str, usage: TokenUsage) -> str:
    return tool_loop("maths", MATHS_PROMPT, task, [CALCULATOR_TOOL], usage)


HELPERS = {"ask_search": ask_search, "ask_maths_llm": ask_maths_llm}


def add_note(title: str, task: str, response: str) -> None:
    with NOTES_FILE.open("a", encoding="utf-8") as f:
        f.write(f"## {title}\nTask: {task}\n\nResponse: {response}\n\n")


def run_multi_agent(question: str, usage: TokenUsage) -> str:
    NOTES_FILE.write_text("", encoding="utf-8")  # start every run with empty notes

    for attempt in range(MAX_ATTEMPTS):
        decision = ask_manager_llm(question, MAX_ATTEMPTS - attempt, usage)
        choice, task = decision.get("next"), decision.get("task", "")
        print(f"  [manager] {choice}: {task}")

        if choice == "finish":
            return decision.get("answer") or STOPPED
        if choice in HELPERS:
            add_note(choice, task, HELPERS[choice](task, usage))
        else:
            add_note("error", task, f"There is no helper called '{choice}'.")

    return STOPPED
