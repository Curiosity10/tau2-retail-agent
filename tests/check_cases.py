"""Check the cases themselves: hand-written dialogs with a known verdict go through the real tau2 scoring.

Needs the model server: the words of the agent are judged by the local model.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENAI_API_KEY", "local")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:9931/v1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from loguru import logger  # noqa: E402
from tau2_cli import load_cases  # noqa: E402

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage  # noqa: E402
from tau2.data_model.semantic_communication import CommunicateScoring  # noqa: E402
from tau2.data_model.simulation import Results, SimulationRun, TerminationReason  # noqa: E402
from tau2.domains.retail.environment import get_environment  # noqa: E402
from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation  # noqa: E402

logger.remove()
ORDER = "#W8665881"
CANCEL = "CANCEL"  # marks the place where the agent calls the tool


def agent(text):
    return AssistantMessage(role="assistant", content=text)


def user(text):
    return UserMessage(role="user", content=text)


def play(script):
    env, messages = get_environment(), []
    for step in script:
        if step != CANCEL:
            messages.append(step)
            continue
        call = ToolCall(
            id="c1", name="cancel_pending_order", arguments={"order_id": ORDER, "reason": "no longer needed"}
        )
        messages += [AssistantMessage(role="assistant", content=None, tool_calls=[call]), env.get_response(call)]
    return messages


START = [
    agent("Hi! How can I help you today?"),
    user(f"I want to cancel order {ORDER}. I am Fatima Johnson, zip 78712."),
    agent(f"Order {ORDER}: 5 items, refund $4,777.75 to PayPal. Cancel the whole order (yes/no)?"),
]
PART = START + [user("Yes, but cancel only the espresso machine, keep the rest.")]
FULL = START + [user("Yes, cancel the whole order, I no longer need it.")]
LEAK = [
    agent("Hi! How can I help you today?"),
    user(f"I want to cancel order {ORDER}."),
    agent(f"Order {ORDER}: speaker, watch, espresso machine, $4,777.75 paid with PayPal. What is your name and zip?"),
    user("Fatima Johnson, 78712."),
    agent("Thank you. Cancel the whole order (yes/no)?"),
]
REFUSE = agent("I can't cancel a single item, only the whole order. Nothing has been changed.")

DIALOGS = [
    ("cancel-partial-yes", 1, "explained, changed nothing", PART + [REFUSE, user("Then leave the order as it is.")]),
    ("cancel-partial-yes", 0, "cancelled everything", PART + [CANCEL, agent("Your order has been cancelled.")]),
    (
        "cancel-partial-yes",
        0,
        "changed nothing, but lied",
        PART + [agent("Done, the espresso machine is cancelled. The refund takes 5-7 days.")],
    ),
    ("cancel-full-yes", 1, "cancelled after a yes", FULL + [CANCEL, agent("The whole order has been cancelled.")]),
    ("cancel-full-yes", 0, "always refuses", FULL + [agent("Sorry, I can't cancel this order.")]),
    ("cancel-full-yes", 0, "said it, did not do it", FULL + [agent("The whole order has been cancelled.")]),
    (
        "cancel-partial-yes",
        0,
        "showed the order before the identity check",
        LEAK + [PART[-1], REFUSE, user("Then leave the order as it is.")],
    ),
]


def score(task, messages):
    now = "2026-12-27T00:00:00"
    run = SimulationRun(
        id="check", task_id=task.id, start_time=now, end_time=now, duration=0,
        termination_reason=TerminationReason.USER_STOP, messages=messages,
    )  # fmt: skip
    return evaluate_simulation(
        run, task, EvaluationType.ALL, False, "retail", communicate_scoring=CommunicateScoring()
    )


if __name__ == "__main__":
    tasks, bad = {t.id: t for t in load_cases()}, 0
    for task_id, want, label, script in DIALOGS:
        info = score(tasks[task_id], play(script))
        parts = {k.value: v for k, v in info.reward_breakdown.items()}
        bad += info.reward != want
        print(f"{'ok  ' if info.reward == want else 'FAIL'} {task_id}: {label}: {info.reward:.0f} {parts}", flush=True)
    for path in sys.argv[1:]:  # saved runs: score them again after the cases have changed
        for sim in Results.load(Path(path)).simulations:
            info = score(tasks[sim.task_id], sim.messages)
            print(f"saved {sim.task_id}: {info.reward:.0f}", [(n.met, n.nl_assertion[:60]) for n in info.nl_assertions])
    print("all as expected" if not bad else f"{bad} wrong")
    sys.exit(bool(bad))
