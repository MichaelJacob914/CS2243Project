#!/bin/bash
# Merge exp17 screen CSVs: one row per (suite, task_id), the latest written, with its episode count.
P=/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/exp17
awk -F, 'FNR>1 && $1!="suite" {k=$1"|"$2; s[k]=$7; n[k]=$6; t[k]=$3} END{for (k in s) {split(k,a,"|"); printf "%s,%s,%s,%s,%s\n", a[1], a[2], s[k], n[k], t[k]}}' $P/screen_*.csv | sort -t, -k1,1 -k2,2n > $P/screen_merged.csv
echo "suite,task_id,success,episodes,task" | cat - $P/screen_merged.csv > $P/screen_merged.tmp && mv $P/screen_merged.tmp $P/screen_merged.csv
