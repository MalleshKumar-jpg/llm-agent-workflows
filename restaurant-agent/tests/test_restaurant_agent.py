"""Run the real graph with a scripted LLM and scripted cook/serve outcomes."""

from types import SimpleNamespace

import pytest
from langgraph.types import Command

from langgraph_project import restaurant_agent as agent

OK, FAIL = 0.0, 0.99


def order(dish, quantity):
    return agent.UserIntent(intent="order", dish_name=dish, quantity=quantity)


def intent(name):
    return agent.UserIntent(intent=name, dish_name="", quantity=0)


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(agent, "MENU", {"Veg Burger": 10, "Paneer Tikka": 3, "Brownie": 0})

    def _run(intents, rolls=()):
        """Return (final state, order in which the nodes ran)."""
        intents, rolls = iter(intents), iter(rolls)
        monkeypatch.setattr(agent, "extract_intent", lambda messages: next(intents))
        monkeypatch.setattr(agent, "write_reply", lambda instruction, messages: instruction)
        # Replace the name in our module only: LangGraph itself also uses random.random().
        monkeypatch.setattr(agent, "random", SimpleNamespace(random=lambda: next(rolls)))

        graph = agent.build_graph()
        config = {"configurable": {"thread_id": "test"}}
        graph_input, path = agent.initial_state(), []
        while True:
            for chunk in graph.stream(graph_input, config, stream_mode="updates"):
                path += [node for node in chunk if node not in ("__interrupt__", "llm")]
            if not graph.get_state(config).next:
                break
            graph_input = Command(resume="scripted")
        assert next(intents, None) is None, "graph ended before using every user message"
        assert next(rolls, None) is None, "graph ended before using every cook/serve roll"
        return graph.get_state(config).values, path

    return _run


def test_happy_path(run):
    state, path = run([order("veg burgers", 2)], [OK, OK])
    assert path == ["ask_user", "order_confirm", "cook", "serve"]
    assert state["status"] == "complete"
    assert state["final_result"] == "completed"
    assert state["order"] == {
        "dish_name": "Veg Burger",
        "required_quantity": 2,
        "available_quantity": "10",
    }


def test_accept_partial_order(run):
    state, path = run([order("Paneer Tikka", 5), intent("accept_partial")], [OK, OK])
    assert path == ["ask_user", "order_confirm", "ask_user", "cook", "serve"]
    assert state["order"]["required_quantity"] == 3
    assert state["order_retries"] == 2
    assert state["final_result"] == "completed"


def test_new_order_after_partial(run):
    state, _ = run([order("Paneer Tikka", 5), order("Veg Burger", 1)], [OK, OK])
    assert state["order"]["dish_name"] == "Veg Burger"
    assert state["final_result"] == "completed"


@pytest.mark.parametrize("dish", ["Sushi", "Brownie"])
def test_unavailable_three_times_ends(run, dish):
    state, path = run([order(dish, 1)] * 3)
    assert path == ["ask_user", "order_confirm"] * 3
    assert state["order"]["available_quantity"] == "0"
    assert state["status"] == "unavailable"
    assert state["order_retries"] == 0
    assert state["final_result"] == "not_completed"


def test_third_order_attempt_can_succeed(run):
    state, _ = run([order("Sushi", 1), order("Sushi", 1), order("Veg Burger", 1)], [OK, OK])
    assert state["final_result"] == "completed"


def test_unrelated_input_is_refused_then_order_works(run):
    state, path = run([intent("unrelated"), order("Veg Burger", 1)], [OK, OK])
    assert path[:3] == ["ask_user", "ask_user", "order_confirm"]
    assert "not a general purpose LLM" in state["messages"][2].text
    assert state["final_result"] == "completed"


def test_missing_quantity_asks_again(run):
    _, path = run([order("Veg Burger", 0), order("Veg Burger", 1)], [OK, OK])
    assert path[:3] == ["ask_user", "ask_user", "order_confirm"]


def test_cannot_accept_partial_without_an_offer(run):
    state, path = run([intent("accept_partial")] * 3)
    assert path == ["ask_user"] * 3
    assert state["final_result"] == "not_completed"


def test_cancel_ends(run):
    state, _ = run([order("Paneer Tikka", 5), intent("cancel")])
    assert state["final_result"] == "not_completed"


# Cook/serve rolls -> expected nodes, final status, cook and serve attempts left, result
@pytest.mark.parametrize(
    "rolls, nodes, status, cook_left, serve_left, result",
    [
        ([FAIL, OK, OK], "cook cook serve", "complete", 1, 2, "completed"),
        ([FAIL, FAIL], "cook cook", "cook_failed", 0, 2, "not_completed"),
        ([OK, FAIL, OK, OK], "cook serve cook serve", "complete", 1, 1, "completed"),
        ([OK, FAIL, OK, FAIL], "cook serve cook serve", "serve_failed", 1, 0, "not_completed"),
        ([OK, FAIL, FAIL], "cook serve cook", "cook_failed", 0, 1, "not_completed"),
        ([FAIL, OK, FAIL, FAIL], "cook cook serve cook", "cook_failed", 0, 1, "not_completed"),
    ],
)
def test_cook_and_serve_retries(run, rolls, nodes, status, cook_left, serve_left, result):
    state, path = run([order("Veg Burger", 1)], rolls)
    assert path[2:] == nodes.split()
    assert state["status"] == status
    assert (state["cook_retries"], state["serve_retries"]) == (cook_left, serve_left)
    assert state["final_result"] == result
    if result == "not_completed":
        assert state["messages"][-1].text.startswith("Apologise")


# ---------------- Test cases from prompt.md ----------------
def test_tc1_order_retries_exhausted(run):
    state, path = run([intent("unrelated"), order("Paneer Tikka", 5), order("Sushi", 1)])
    assert path == ["ask_user", "ask_user", "order_confirm", "ask_user", "order_confirm"]
    assert state["status"] == "unavailable"
    assert state["order_retries"] == 0
    assert state["final_result"] == "not_completed"


def test_tc2_cook_and_serve_each_fail_once_then_succeed(run):
    state, path = run([order("Veg Burger", 1)], [FAIL, OK, FAIL, OK, OK])
    assert path[2:] == ["cook", "cook", "serve", "cook", "serve"]
    assert state["status"] == "complete"
    assert state["final_result"] == "completed"


def test_tc3_serve_fails_twice_and_cook_is_exhausted(run):
    state, path = run(
        [order("Paneer Tikka", 5), order("Veg Burger", 1)], [FAIL, OK, FAIL, OK, FAIL]
    )
    assert path[4:] == ["cook", "cook", "serve", "cook", "serve"]
    assert state["status"] == "serve_failed"
    assert state["cook_retries"] == 0
    assert state["final_result"] == "not_completed"


def test_rejecting_partial_in_its_own_message_is_free(run):
    state, path = run(
        [intent("unrelated"), order("Paneer Tikka", 5), intent("reject_partial"), order("Sushi", 1)]
    )
    assert path[-2:] == ["ask_user", "order_confirm"]
    assert state["order_retries"] == 0
    assert state["final_result"] == "not_completed"


def test_rejecting_twice_costs_an_attempt(run):
    state, _ = run([order("Paneer Tikka", 5)] + [intent("reject_partial")] * 3)
    assert state["order_retries"] == 0
    assert state["final_result"] == "not_completed"
