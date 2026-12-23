"""The usual tau2 command line, with my_agent registered (tau2-bench itself stays unchanged)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.my_agent import create_my_agent  # noqa: E402
from tau2.cli import main  # noqa: E402
from tau2.registry import registry  # noqa: E402

registry.register_agent_factory(create_my_agent, "my_agent")

if __name__ == "__main__":
    main()
