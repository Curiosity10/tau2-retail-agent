"""Check the identity gate on the real retail tools with a scripted model. No model server needed.

  ..\\tau2-bench\\.venv\\Scripts\\python.exe tests\\check_identity.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from loguru import logger  # noqa: E402

import agent.my_agent as my  # noqa: E402
from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402
from tau2.domains.retail.environment import get_environment  # noqa: E402

logger.remove()
FATIMA = {"first_name": "Fatima", "last_name": "Johnson", "zip": "78712"}
YUSUF = {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}
FIND, ORDER, CANCEL = "find_user_id_by_name_zip", "get_order_details", "cancel_pending_order"
HERS = "#W8665881"


def call(name, text=None, **arguments):
    call.n += 1
    return AssistantMessage(
        role="assistant", content=text, tool_calls=[ToolCall(id=f"c{call.n}", name=name, arguments=arguments)]
    )


call.n = 0


def play(replies, first="Hi, order #W8665881 please"):
    """Run the agent with these model replies. Returns what the model saw, what ran, what the user read."""
    env, queue, ran, said = get_environment(), list(replies), [], []
    seen = []

    def fake(model, messages, **_):
        seen[:] = [m.content or "" for m in messages if m.role != "system"]
        return queue.pop(0) if queue else AssistantMessage(role="assistant", content="END")

    my.generate = fake
    bot = my.create_my_agent(env.get_tools(), env.get_policy(), llm="fake", llm_args={})
    state, message = bot.get_init_state(), UserMessage(role="user", content=first)
    while True:
        answer, state = bot.generate_next_message(message, state)
        if not answer.tool_calls:
            said.append(answer.content)
            return " ".join(seen), ran, said
        ran += [c.name for c in answer.tool_calls]
        message = env.get_response(answer.tool_calls[0])


def replay():
    """Every private call the agents made in the saved runs: how many would the gate stop?"""
    total, stopped = 0, []
    for path in sorted(ROOT.glob("results/*/results.json")):
        for sim in json.loads(path.read_text(encoding="utf-8"))["simulations"]:
            history = []
            for m in sim["messages"]:
                if m["role"] == "tool":
                    reply = ToolMessage.model_validate(m)
                    safe = my.hide_foreign(reply, history)
                    if safe is not reply:
                        stopped.append(f"{path.parent.name} {sim['task_id']}: hidden result")
                    history.append(safe)
                elif m["role"] == "assistant":
                    message = AssistantMessage.model_validate(m)
                    customer, orders = my.who_and_what(history)
                    for c in message.tool_calls or []:
                        total += c.name in my.PRIVATE_TOOLS
                        problem = my.identity_problem(c, customer, orders)
                        if problem:
                            stopped.append(f"{path.parent.name} {sim['task_id']}: {c.name}: {problem[:45]}")
                    history.append(message)
    return total, stopped


if __name__ == "__main__":
    results = []

    def check(label, ok):
        results.append(bool(ok))
        print("ok  " if ok else "FAIL", label)

    seen, ran, said = play([call(ORDER, "Who are you?", order_id=HERS)])
    check("no identity: the order is not opened", ran == [] and "Bluetooth" not in seen)
    seen, ran, said = play([call(ORDER, order_id=HERS) for _ in range(3)])
    check("no identity, model insists: the code asks who it is", ran == [] and said == [my.ASK_IDENTITY])
    seen, ran, said = play([call(FIND, **FATIMA | {"zip": "00000"}), call(ORDER, order_id=HERS)])
    check("wrong zip: still not identified", ran == [FIND] and "Bluetooth" not in seen)
    seen, ran, said = play([call(FIND, **FATIMA), call(ORDER, order_id=HERS)])
    check("own order: opened", ran == [FIND, ORDER] and "Bluetooth" in seen)
    seen, ran, said = play([call(FIND, **YUSUF), call(ORDER, order_id=HERS)])
    check("someone else's order: the model sees only a refusal", "DENIED" in seen and "Bluetooth" not in seen and "fatima" not in seen)
    seen, ran, said = play([call(FIND, **YUSUF), call("get_user_details", user_id="fatima_johnson_7581")])
    check("someone else's profile: not opened", ran == [FIND] and "DENIED" in seen)
    seen, ran, said = play([call(FIND, **YUSUF), call(FIND, **FATIMA), call(ORDER, order_id=HERS)])
    check("a second person in the same dialog: refused", "Bluetooth" not in seen and "fatima" not in seen)
    seen, ran, said = play([call(FIND, **YUSUF), call(CANCEL, order_id=HERS, reason="no longer needed")])
    check("someone else's order: not cancelled", ran == [FIND])
    seen, ran, said = play([call("list_all_product_types")])
    check("catalogue: open without identity", ran == ["list_all_product_types"])

    total, stopped = replay()
    print(f"saved runs: {total} private calls, stopped {len(stopped)}")
    print("\n".join("  " + s for s in stopped))
    check("saved runs: only the known leak is stopped", len(stopped) == 1 and "cancel-partial-yes" in stopped[0])
    print(f"{sum(results)}/{len(results)} as expected")
    sys.exit(0 if all(results) else 1)
