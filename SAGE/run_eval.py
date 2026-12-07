#!/usr/bin/env python3
"""One-click evaluation entry for a new model on the chitchat / challenging suites.

The official SAGE interfaces (simulator_response.py, npc_response.py) are loaded
unchanged; their call_llm placeholders are injected with configured API callers.
Results are written as .jsonl (one dialogue per 100-scenario profile) and can be
summarized by compute_statistics.py.

Usage:
    python3 run_eval.py --suite all --config api_config.json --output-dir eval_results
    python3 run_eval.py --suite challenging --config api_config.json --dry-run
"""
import argparse
import importlib.util
import json
import os
import re
import sys

from llm_api import make_caller

SUITES = ("chitchat", "challenging")
MAX_TURNS = 10
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def run_suite(suite, config, output_dir, limit, dry_run):
    suite_dir = os.path.join(BASE_DIR, suite)
    simulator = load_module("sim_" + suite, os.path.join(suite_dir, "simulator_response.py"))
    npc = load_module("npc_" + suite, os.path.join(suite_dir, "npc_response.py"))

    simulator_call, _ = make_caller(config.get("simulator", {}), "SIM")
    npc_call, model = make_caller(config.get("npc", {}), "NPC")
    simulator.call_llm = simulator_call
    npc.call_llm = npc_call

    profiles = read_jsonl(os.path.join(suite_dir, "profile", "simulator_profile_withfirsttalk.jsonl"))
    if limit:
        profiles = profiles[:limit]

    safe_model = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "{}_{}.jsonl".format(suite, safe_model))

    done = set()
    if os.path.exists(output_path):
        for row in read_jsonl(output_path):
            done.add(row.get("id"))

    pending = [p for p in profiles if p.get("id") not in done]
    print("[{}] model={} profiles={} pending={} output={}".format(
        suite, model, len(profiles), len(pending), output_path))
    if dry_run:
        return output_path

    with open(output_path, "a", encoding="utf-8") as out:
        for profile in pending:
            player = simulator.player_init(id=profile["id"])
            for turn in range(1, MAX_TURNS + 1):
                if turn == 1:
                    player["history"].append({
                        "role": "user",
                        "content": profile["first_talk"],
                        "emotion-point": player["emo_point"],
                    })
                else:
                    player = simulator.chat_player(player)
                    last = player["history"][-1]
                    text = last.get("content", "")
                    if "再见" in text or "拜拜" in text:
                        break
                    point = last.get("emotion-point", player["emo_point"])
                    if point >= 100 or point < 10:
                        break
                reply = npc.call_npc(player["history"])
                player["history"].append({"role": "assistant", "content": reply})
            out.write(json.dumps(player, ensure_ascii=False) + "\n")
            out.flush()
    print("[{}] finished, wrote {}".format(suite, output_path))
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES + ("all",), default="all")
    parser.add_argument("--config", default="api_config.json", help="API config JSON")
    parser.add_argument("--output-dir", default="eval_results")
    parser.add_argument("--limit", type=int, default=0, help="only run first N profiles")
    parser.add_argument("--dry-run", action="store_true", help="validate config/profiles without calling APIs")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = json.load(f)

    suites = SUITES if args.suite == "all" else (args.suite,)
    for suite in suites:
        try:
            run_suite(suite, config, args.output_dir, args.limit, args.dry_run)
        except Exception as exc:
            print("[{}] ERROR: {}".format(suite, exc), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
