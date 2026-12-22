# Restaurant Order Agent

A terminal agent that takes a food order, checks it against a menu, then cooks and serves it. It is built with LangGraph and covers retries, routing on state, and pausing the graph to ask the customer a question.

## How it works

1. `ask_user` pauses the graph with `interrupt()` and waits for the customer to type.
2. `llm` extracts the intent, dish and quantity as structured output. It is the hub: every other node returns to it, and the next step depends on the `status` and retry counters in the state.
3. `order_confirm` checks the menu. The order is confirmed, partly available or unavailable. If it is partly available, the customer can accept the smaller quantity or order something else.
4. `cook` and `serve` are simulated, and each succeeds 60% of the time. A failed cook is retried. A failed serve goes back to `cook`.
5. The customer gets 3 order attempts. Cook and serve get 2 attempts each. When a counter runs out, the agent apologises and the order is closed.

## Graph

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

## One order

This is an order that goes through after the customer accepts a smaller quantity.

```mermaid
sequenceDiagram
    actor Customer
    participant LLM as llm (hub)
    participant Menu as order_confirm
    participant Kitchen as cook / serve

    Customer->>LLM: 6 momos please
    LLM->>Menu: Momos x 6
    Menu-->>LLM: partial, 4 available
    LLM->>Customer: Only 4 left, is that okay?
    Customer->>LLM: Yes, 4 is fine
    rect rgba(120,120,255,0.08)
        Note over LLM,Kitchen: Retried while attempts are left
        LLM->>Kitchen: cook
        Kitchen-->>LLM: ready
        LLM->>Kitchen: serve
        Kitchen-->>LLM: complete
    end
    LLM->>Customer: Your order is complete
```

## Example output

A real run. The kitchen failed twice here, so the order was closed. Cooking and serving are random, so other runs end differently. The indented lines show which node ran and what it changed.

```text
Agent: Welcome! Tell me one dish and the quantity you would like to order.
You: 6 momos please
  [ask_user] {'status': 'user_replied'}
  [llm] {'order': {'dish_name': 'momos', 'required_quantity': 6, 'available_quantity': ''}, 'status': 'order_received'}
  [order_confirm] {'order': {'dish_name': 'Momos', 'required_quantity': 6, 'available_quantity': '4'}, 'status': 'partial', 'order_retries': 2}
  [llm] {'final_result': ''}

Agent: We only have 4 momos available; would you like to go ahead with those or place a different order? Attempts left: 2.
You: yes, 4 is fine
  [ask_user] {'status': 'user_replied'}
  [llm] {'order': {'dish_name': 'Momos', 'required_quantity': 4, 'available_quantity': '4'}, 'status': 'confirmed'}
  [cook] {'status': 'cook_failed', 'cook_retries': 1}
  [cook] {'status': 'cook_failed', 'cook_retries': 0}
  [llm] {'final_result': 'not_completed'}

Agent: We’re sorry, but we couldn’t cook the 4 momos even after retrying, so the order is now closed and not completed.

Final result: not_completed
```

## Stack

- LangGraph, LangChain
- Groq API (`openai/gpt-oss-120b`)
- Pydantic for structured output
- pytest

## Run it

Needs [uv](https://docs.astral.sh/uv/) and a Groq API key.

```bash
git clone https://github.com/MalleshKumar-jpg/llm-agent-workflows.git
cd llm-agent-workflows/restaurant-agent
echo "GROQ_API_KEY=your_key_here" > .env
```

```bash
uv run langgraph-project
```

## Tests

`uv run pytest -q` runs 21 tests on the real graph with scripted LLM replies and scripted cook/serve results, so they need no API key.
