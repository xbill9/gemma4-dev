#!/bin/sh
orig=$(cat /sys/firmware/acpi/platform_profile); echo "$orig" > original-profile.txt
for p in low-power quiet balanced performance; do
  echo $p | sudo tee /sys/firmware/acpi/platform_profile >/dev/null; sleep 60
  mkdir -p $p; cat /sys/firmware/acpi/platform_profile > $p/profile.txt; (cd $p && sh ../run.sh)
done
echo $orig | sudo tee /sys/firmware/acpi/platform_profile >/dev/null
