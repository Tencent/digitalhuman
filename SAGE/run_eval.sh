#!/usr/bin/env bash
# One-click SAGE evaluation for a new model.
# Usage:
#   cp api_config.example.json api_config.json   # then fill in your API
#   bash run_eval.sh challenging                 # or: chitchat / all
#   bash run_eval.sh all api_config.json         # custom config path
set -euo pipefail
cd "$(dirname "$0")"

SUITE="${1:-all}"
CONFIG="${2:-api_config.json}"

if [ ! -f "$CONFIG" ]; then
    echo "API config not found: $CONFIG" >&2
    echo "Copy api_config.example.json to api_config.json and fill in your API," >&2
    echo "or set SAGE_SIM_* / SAGE_NPC_* environment variables." >&2
    exit 1
fi

mkdir -p eval_results
python3 run_eval.py --suite "$SUITE" --config "$CONFIG" --output-dir eval_results
python3 compute_statistics.py --input-dir eval_results --output eval_results/emotion_statistics.csv
echo "Done. Results and score table are in eval_results/"
