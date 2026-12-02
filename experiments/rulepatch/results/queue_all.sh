#!/bin/bash
# Unattended queue for everything left (free, local, except the Haiku reference ~ $3 counted in the rulepatch cap).
cd /Users/subham/Desktop/codes/weightspaceprogrammingclaude
R=experiments/rulepatch/results
waitfor() { while pgrep -f "$1" >/dev/null; do sleep 60; done; }
# 1) RuleCall accuracy runs (states 0 and 5)
venv/bin/python -m experiments.rulecall.run --state 0 > experiments/rulecall/results/state0.log 2>&1
venv/bin/python -m experiments.rulecall.run --state 5 > experiments/rulecall/results/state5.log 2>&1
# 2) LoRA / GRACE patch chains after the LoRA base model exists
waitfor "rulepatch.llm_ft --base"
venv/bin/python -m experiments.rulepatch.llm_ft --lora > $R/llm_ft/lora.log 2>&1
venv/bin/python -m experiments.rulepatch.llm_ft --grace > $R/llm_ft/grace.log 2>&1
# 3) same-architecture gradient patch chains
venv/bin/python -m experiments.rulepatch.grad --chain all > $R/grad/chain_all.log 2>&1
venv/bin/python -m experiments.rulepatch.grad --chain moe > $R/grad/chain_moe.log 2>&1
# 4) free-text rule layers once both WSP chains are done, and the Haiku reference
waitfor "rulepatch.run --chain"
waitfor "nl_pipeline.sh"
venv/bin/python -m experiments.rulepatch.nl_eval --layers --chain-seed 1 > $R/nl/layers_s1.log 2>&1
venv/bin/python -m experiments.rulepatch.nl_eval --layers --chain-seed 2 > $R/nl/layers_s2.log 2>&1
venv/bin/python -m experiments.rulepatch.nl_eval --frontier > $R/nl/frontier.log 2>&1
# 5) RuleCall latency on an idle GPU
waitfor "rulepatch.llm_icl"
venv/bin/python -m experiments.rulecall.run --state 0 --limit 40 > experiments/rulecall/results/latency.log 2>&1
echo ALL DONE > $R/queue_all.done
