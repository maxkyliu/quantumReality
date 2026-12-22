#!/usr/bin/env bash
# Regenerate the D8 report figures from the experiment library (needs the plot extra).
# Usage: bash docs/report/make_figures.sh   (from the repository root)
set -euo pipefail
lib=src/qreality/experiments/library
out=docs/report/figures
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for spec in exp1_baseline_decoherence exp2_redundant_records exp3_observer_access \
            exp6_feedback_sweep exp7_noise_robustness exp8_consensus_sweep; do
  qreality sweep "$lib/sweeps/$spec.yaml" --out "$work/$spec" --plot
  cp "$work/$spec/sweep.png" "$out/$spec.png"
done
qreality consensus "$lib/consensus/exp8_consensus.yaml" --out "$work/exp8" --plot
cp "$work/exp8/consensus.png" "$out/exp8_consensus.png"
qreality run "$lib/exp4_delayed_access.yaml" --out "$work/exp4" --plot
cp "$work/exp4/timeline.png" "$out/exp4_delayed_access.png"
