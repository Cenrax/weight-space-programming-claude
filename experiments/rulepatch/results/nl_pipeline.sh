#!/bin/bash
# waits for the structured ICL run to free the GPU, then runs the free-text extraction and in-context arms
cd /Users/subham/Desktop/codes/weightspaceprogrammingclaude
while pgrep -f "rulepatch.llm_icl" >/dev/null; do sleep 60; done
venv/bin/python -m experiments.rulepatch.nl_eval --extract > experiments/rulepatch/results/nl/extract.log 2>&1
venv/bin/python -m experiments.rulepatch.nl_eval --icl > experiments/rulepatch/results/nl/icl.log 2>&1
