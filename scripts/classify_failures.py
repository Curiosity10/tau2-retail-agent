"""Label failed tau2 tasks: did the user simulator close the dialog, or did the agent err?

Usage: python scripts/classify_failures.py results/*/results.json
"""

import json
import re
import sys

STOP = "###STOP###"
# A consent or a new request sent together with STOP: the agent never got a turn to act on it.
PENDING = re.compile(
    r"\b(yes|yeah|go ahead|confirm(ed)?|proceed|actually|just do|instead|i want|i'd like|can you|please)\b",
    re.IGNORECASE,
)


def classify(sim):
    last = sim["messages"][-1]
    text = last.get("content") or ""
    closed = (
        sim["termination_reason"] == "user_stop"
        and last["role"] == "user"
        and STOP in text
        and PENDING.search(text)
    )
    return "user closed the dialog" if closed else "agent error"


def main(paths):
    for path in paths:
        with open(path, encoding="utf-8") as f:
            sims = json.load(f)["simulations"]
        print(path)
        for sim in sims:
            if sim["reward_info"]["reward"] == 1:
                continue
            users = [m["content"] for m in sim["messages"] if m["role"] == "user" and m.get("content")]
            print(f"  task {sim['task_id']}: {classify(sim)} ({sim['termination_reason']})")
            print(f"    last user message: {users[-1].replace(chr(10), ' ')}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
