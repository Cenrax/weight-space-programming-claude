#!/bin/bash
cd /Users/subham/Desktop/codes/weightspaceprogrammingclaude
while pgrep -f "experiments.rulecall.run --state 5" >/dev/null || ! [ -s experiments/rulecall/results/state5.log ]; do sleep 60; done
while pgrep -f "experiments.rulecall.run --state 5" >/dev/null; do sleep 60; done
venv/bin/python -m experiments.rulecall.run --state 0 --arms A_bound > experiments/rulecall/results/abound0.log 2>&1
venv/bin/python -m experiments.rulecall.run --state 5 --arms A_bound > experiments/rulecall/results/abound5.log 2>&1
