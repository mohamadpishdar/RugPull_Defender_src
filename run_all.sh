#!/usr/bin/env bash
# Reproduces every number, table and figure of the paper from the released inputs.
# CPU only; about 40 minutes on a recent machine. Outputs go to results/.
# Scripts 10 and 11 read the recompiled bytecode released in bytecode/attacks_runtime_bytecode.zip;
# bytecode/compile_attacks.py rebuilds it (about an hour; it downloads the solc releases it needs).
set -euo pipefail
cd "$(dirname "$0")/evaluation"
for s in 01_grouped_split 02_main_results 03_codebert_seeds 04_temporal_split \
         05_operating_points 06_crpwarner_timeouts 07_external_projects 09_compiler_check \
         10_compiler_attack 11_compiler_augmentation; do
  echo "== $s"
  python3 "$s.py" | tee "../results/log_$s.txt"
done
echo "== 04_temporal_split --dates first_transfer"
python3 04_temporal_split.py --dates first_transfer | tee ../results/log_04_temporal_split_first_transfer.txt
echo "== 08_figures"
python3 08_figures.py | tee ../results/log_08_figures.txt
