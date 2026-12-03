"""Register the Policy Pack gateway agent with tau2 and run the normal tau2 CLI (benchmark code unchanged).
  cd vendor/tau2-bench && uv run python ../../experiments/policypack/run_tau.py run --agent policy_gate ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tau2.registry import registry  # noqa: E402
from gate import create_policy_gate_agent  # noqa: E402

registry.register_agent_factory(create_policy_gate_agent, "policy_gate")
from tau2.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["tau2"] + sys.argv[1:]
    main()
