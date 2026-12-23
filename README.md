# LLM Agent Workflows

Two terminal projects that look at different ways to structure an LLM agent: a fixed graph with state and retries, and a manager that hands work to helper agents.

| Project | What it shows |
|---|---|
| [restaurant-agent](restaurant-agent/) | A food ordering agent built with LangGraph: routing on state, retries, pausing to ask the customer, 21 tests |
| [single-vs-multi](single-vs-multi/) | The same question answered by one agent and by a manager with two helpers, with token usage compared. No agent framework |

Each folder is a separate [uv](https://docs.astral.sh/uv/) project. Its README has more diagrams, the full example run and the commands to run it.

## Restaurant agent

Takes a food order in the terminal, checks it against a menu, then cooks and serves it. Every node returns to one `llm` node, which picks the next step from the order status and the retry counters. Cooking and serving are simulated and can fail, so the agent has to retry or close the order.

```mermaid
flowchart TD
    START([START]) --> ask_user["ask_user<br/>waits for the customer"]
    ask_user --> llm{"llm<br/>reads status, picks next step"}
    llm -- "need an answer" --> ask_user
    llm -- "order received" --> order_confirm["order_confirm<br/>checks the menu"]
    order_confirm --> llm
    llm -- "confirmed, or retry" --> cook["cook<br/>60% success"]
    cook --> llm
    llm -- "ready" --> serve["serve<br/>60% success"]
    serve --> llm
    llm -- "completed or closed" --> END([END])
```

Part of a real run, where the menu has fewer momos than the customer asked for:

```text
You: 6 momos please
  [ask_user] {'status': 'user_replied'}
  [llm] {'order': {'dish_name': 'momos', 'required_quantity': 6, 'available_quantity': ''}, 'status': 'order_received'}
  [order_confirm] {'order': {'dish_name': 'Momos', 'required_quantity': 6, 'available_quantity': '4'}, 'status': 'partial', 'order_retries': 2}
  [llm] {'final_result': ''}

Agent: We only have 4 momos available; would you like to go ahead with those or place a different order? Attempts left: 2.
```

Full details, diagrams and how to run: [restaurant-agent/README.md](restaurant-agent/README.md)

## Single agent vs multi-agent

Runs the same question through one agent that has both tools, and through a manager with a search helper and a maths helper. It then compares the tokens each used. It is written directly on the Groq API, with no agent framework.

```mermaid
flowchart LR
    Q["Question"] --> M["Manager<br/>max 5 turns"]
    M -- "search task" --> S["Search helper"]
    M -- "maths task" --> H["Maths helper"]
    S <--> T["web_search<br/>Tavily"]
    H <--> C["calculator"]
    S -- "reply" --> N[("notes.md")]
    H -- "reply" --> N
    N -- "read every turn" --> M
    M -- "finish" --> R["Answer"]
```

Token usage from a real run with the default question:

```text
                      calls    input   output    total
SINGLE TOTAL              6     6237     1426     7663
  manager                 3     1525      933     2458
  search                  3     2148      439     2587
  maths                   5     2065      616     2681
MULTI TOTAL              11     5738     1988     7726

The multi-agent system used more: 63 extra tokens (1.01x).
```

This is one run, so the numbers will change from run to run. Tokens from two malformed single-agent replies are not counted.

Full details, diagrams and how to run: [single-vs-multi/README.md](single-vs-multi/README.md)

## Stack

- Python, uv
- Groq API (`openai/gpt-oss-120b`)
- LangGraph (restaurant-agent)
- Tavily search (single-vs-multi)
