"""Run one question through both systems and compare their token usage."""

import sys

from groq import RateLimitError

from .llm import MODEL, STOPPED, TokenUsage
from .multi_agent import run_multi_agent
from .single_agent import ask_llm

TEST_QUESTION = (
    "Find the current populations of India and Japan. How many times larger is India's? "
    "If India grows 0.9% a year for 5 years, what will its population be, "
    "and what is the difference from Japan's population today?"
)


def print_comparison(single: TokenUsage, multi: TokenUsage) -> None:
    print(f"\n{'':<20}{'calls':>7}{'input':>9}{'output':>9}{'total':>9}")
    for system, usage in (("single", single), ("multi", multi)):
        if system == "multi":
            for agent, row in usage.agents.items():
                total = row["input"] + row["output"]
                print(f"  {agent:<18}{row['calls']:>7}{row['input']:>9}{row['output']:>9}{total:>9}")
        print(
            f"{system.upper() + ' TOTAL':<20}{usage.sum('calls'):>7}"
            f"{usage.sum('input'):>9}{usage.sum('output'):>9}{usage.total:>9}"
        )

    if single.total == multi.total:
        print("\nBoth systems used the same number of tokens.")
        return
    name = "multi-agent" if multi.total > single.total else "single-agent"
    high, low = max(single.total, multi.total), min(single.total, multi.total)
    print(f"\nThe {name} system used more: {high - low} extra tokens ({high / low:.2f}x).")


def main() -> None:
    try:
        run_comparison()
    except RateLimitError as e:
        sys.exit(f"\nGroq rate limit reached, so the comparison did not finish.\n{e}")


def run_comparison() -> None:
    question = " ".join(sys.argv[1:]) or TEST_QUESTION
    print(f"Model: {MODEL}\nQuestion: {question}")

    single_usage, multi_usage = TokenUsage(), TokenUsage()

    print("\n=== Single agent ===")
    single_answer = ask_llm(question, single_usage)
    print(f"\n{single_answer}")

    print("\n=== Multi-agent ===")
    multi_answer = run_multi_agent(question, multi_usage)
    print(f"\n{multi_answer}")

    print("\n=== Token usage ===")
    print_comparison(single_usage, multi_usage)
    if STOPPED in (single_answer, multi_answer):
        print("Note: a system stopped before answering, so this is not a fair comparison.")
