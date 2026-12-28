"""Check when the fixed simulator may leave: the last customer message of every saved run. No model server needed.

  ..\\tau2-bench\\.venv\\Scripts\\python.exe tests\\check_patient_user.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from agent.patient_user import STOP, hold_stop  # noqa: E402

RUNS = ["baseline-10", "retail-10-15", "retail-16-23", "mine-2", "mine-10", "cases-mine-1", "cases-mine-2"]

if __name__ == "__main__":
    cut = held = extra = finished = 0
    for run in RUNS:
        for sim in json.loads((ROOT / "results" / run / "results.json").read_text(encoding="utf-8"))["simulations"]:
            text = sim["messages"][-1]["content"]
            stays = STOP in text and STOP not in hold_stop(text)
            if sim["reward_info"]["reward"] == 1:
                finished += 1
                extra += stays  # not an error: one more exchange before goodbye
                if stays:
                    print(f"  one more turn: {run} {sim['task_id']}: {text[:90]!r}")
            else:
                cut += 1
                held += stays
                if not stays:
                    print(f"  FAIL still leaves: {run} {sim['task_id']}: {text[-90:]!r}")
    print(f"cut-off dialogs now held: {held}/{cut}; finished dialogs with an extra turn: {extra}/{finished}")
    sys.exit(held != cut)
