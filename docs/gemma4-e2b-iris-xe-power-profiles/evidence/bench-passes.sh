#!/bin/sh
# Two more llama-bench passes over the three profiles, profile order rotated per pass; 60 s settle each.
grep -q x86_pkg_temp /sys/class/thermal/thermal_zone8/type || exit 1
orig=$(cat /sys/firmware/acpi/platform_profile); echo "$orig" > original-profile.txt
for pass in "2:performance balanced low-power" "3:balanced low-power performance"; do
  n=${pass%%:*}
  for p in ${pass#*:}; do
    echo $p | sudo tee /sys/firmware/acpi/platform_profile >/dev/null; sleep 60
    d=pass$n/$p; mkdir -p $d; cat /sys/firmware/acpi/platform_profile > $d/profile.txt; date -Iseconds > $d/start.txt
    (cd $d && sh ../../run.sh)
  done
done
echo $orig | sudo tee /sys/firmware/acpi/platform_profile >/dev/null
