#!/bin/bash
# Baselines E4B and 12B on the 500 test tasks (seeds 0-49), then 12B training trajectories (seeds 1000-1149).
cd "$(dirname "$0")"
python3 -u adk_agent.py . e4b 0 50 >> driver.log 2>&1
python3 -u adk_agent.py . 12b 0 50 >> driver.log 2>&1
python3 -u adk_agent.py . 12b 1000 150 >> driver.log 2>&1
echo "$(date '+%F %T') chain1 done" >> driver.log
