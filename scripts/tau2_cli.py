"""The usual tau2 command line with my_agent and my own cases registered (tau2-bench itself stays unchanged)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.my_agent import create_my_agent  # noqa: E402
from agent.patient_user import PatientUser  # noqa: E402
from tau2.cli import main  # noqa: E402
from tau2.data_model.tasks import Task  # noqa: E402
from tau2.registry import registry  # noqa: E402

CASES = Path(__file__).resolve().parents[1] / "cases" / "confirmation.json"


def load_cases(task_split_name=None):
    return [Task.model_validate(c) for c in json.loads(CASES.read_text(encoding="utf-8"))]


registry.register_agent_factory(create_my_agent, "my_agent")
registry.register_user(PatientUser, "patient_user")
registry.register_tasks(load_cases, "my_cases")

if __name__ == "__main__":
    main()
