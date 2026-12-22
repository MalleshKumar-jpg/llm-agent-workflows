# LLM Agent Workflows

Two terminal projects that look at different ways to structure an LLM agent: a fixed graph with state and retries, and a manager that hands work to helper agents.

| Project | What it shows |
|---|---|
| [restaurant-agent](restaurant-agent/) | A food ordering agent built with LangGraph: routing on state, retries, pausing to ask the customer, 21 tests |
| [single-vs-multi](single-vs-multi/) | The same question answered by one agent and by a manager with two helpers, with token usage compared. No agent framework |

Each folder is a separate [uv](https://docs.astral.sh/uv/) project. Its README has the diagrams, a real example run and the commands to run it.

## Stack

- Python, uv
- Groq API (`openai/gpt-oss-120b`)
- LangGraph (restaurant-agent)
- Tavily search (single-vs-multi)
