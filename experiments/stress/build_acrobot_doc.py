"""Round 3: build the Acrobot environment description for the repair/audit prompts, the same way exp4 built its
docs (installed Gymnasium source verbatim, rendering removed).  -> experiments/stress/prompts/env_acrobot.md"""
import inspect, re, sys, textwrap
from pathlib import Path
import gymnasium
from gymnasium.envs.classic_control import acrobot as ac
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.exp4.build_env_docs import doc_sections, drop_blocks  # noqa: E402

E = ac.AcrobotEnv
doc = doc_sections(E.__doc__, ("## Arguments", "## Version History"))
cls_src = inspect.getsource(E)
consts = "\n".join(l for l in cls_src.splitlines() if re.match(r"\s{4}[A-Z_a-z]+ = ", l) and "render" not in l
                   and "metadata" not in l and "domain_fig" not in l and "action_arrow" not in l and "screen" not in l)
parts = [textwrap.dedent(consts)]
for fn in (E.reset, E.step, E._get_ob, E._terminal, E._dsdt):
    parts.append(textwrap.dedent(inspect.getsource(fn)))
parts += [textwrap.dedent(inspect.getsource(ac.wrap)), textwrap.dedent(inspect.getsource(ac.bound)),
          textwrap.dedent(inspect.getsource(ac.rk4))]
src = drop_blocks("\n".join(parts), ['if self.render_mode == "human"'])
src = re.sub(r"\n{3,}", "\n\n", src)
out = (f"# Environment: Acrobot-v1 (Gymnasium {gymnasium.__version__})\n\n"
       "Created with `gymnasium.make(\"Acrobot-v1\")`: the episode is truncated after **500 steps** (TimeLimit wrapper).\n\n"
       "## Documentation (from the class docstring)\n\n" + doc +
       "\n\n## Source (gymnasium/envs/classic_control/acrobot.py, rendering removed)\n\n```python\n" + src.strip() + "\n```\n")
p = Path(__file__).resolve().parent / "prompts" / "env_acrobot.md"
p.write_text(out)
print(p, len(out))
