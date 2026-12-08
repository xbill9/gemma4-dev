#!/bin/bash
cd "$(dirname "$0")"
while pgrep -f "^python3 -u run.py" >/dev/null; do sleep 30; done
MM_ONLY=12B-audio python3 -u run.py . >> driver.log 2>&1
