#!/bin/sh
# Rerun run.sh under the balanced and performance ACPI platform profiles, then restore the original.
orig=$(cat /sys/firmware/acpi/platform_profile)
for p in balanced performance; do
  echo $p | sudo tee /sys/firmware/acpi/platform_profile >/dev/null
  sleep 60
  mkdir -p $p; cat /sys/firmware/acpi/platform_profile > $p/profile.txt
  (cd $p && ../run.sh)
done
echo $orig | sudo tee /sys/firmware/acpi/platform_profile >/dev/null
