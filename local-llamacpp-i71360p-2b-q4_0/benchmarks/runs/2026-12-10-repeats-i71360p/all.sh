#!/bin/sh
cd "$(dirname "$0")"
date -Iseconds > started.txt
sh bench-passes.sh > bench-passes.log 2>&1
python3 serve2.py . > serve2.log 2>&1
echo $? > serve2.exit
date -Iseconds > finished.txt
cat /sys/firmware/acpi/platform_profile > final-profile.txt
