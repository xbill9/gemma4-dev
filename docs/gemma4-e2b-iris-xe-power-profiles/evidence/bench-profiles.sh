#!/bin/sh
# As the i5-1340P profiles.sh; this host offers low-power, balanced, performance (no quiet).
orig=$(cat /sys/firmware/acpi/platform_profile); echo "$orig" > original-profile.txt
for p in $(cat /sys/firmware/acpi/platform_profile_choices); do
  echo $p | sudo tee /sys/firmware/acpi/platform_profile >/dev/null; sleep 60
  mkdir -p $p; cat /sys/firmware/acpi/platform_profile > $p/profile.txt; (cd $p && sh ../run.sh)
done
echo $orig | sudo tee /sys/firmware/acpi/platform_profile >/dev/null
