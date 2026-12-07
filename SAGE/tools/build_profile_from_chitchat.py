#!/usr/bin/env python3
"""Convert a local chitchat dialogue-result file into the official SAGE profile schema.

Only public schema fields are kept:
    id, player, scene, main_cha, cha_group, task, first_talk
Internal-only fields (3-question, target, character, emo_*, history) are dropped.
The first_talk is extracted from the first user turn of the dialogue.

Usage:
    python3 build_profile_from_chitchat.py --input RESULT.jsonl --output profile.jsonl
"""
import argparse
import ast
import json
import os


def first_user_turn(history):
    if isinstance(history, str):
        try:
            history = ast.literal_eval(history)
        except (ValueError, SyntaxError):
            return ""
    if not isinstance(history, list):
        return ""
    for message in history:
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="chitchat result .jsonl")
    ap.add_argument("--output", required=True, help="SAGE-format profile .jsonl")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    count = 0
    with open(args.input, "r", encoding="utf-8") as src, \
            open(args.output, "w", encoding="utf-8") as dst:
        for line in src:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            record = {
                "id": row.get("id", ""),
                "player": row.get("player", ""),
                "scene": row.get("scene", ""),
                "main_cha": row.get("main_cha", ""),
                "cha_group": [],
                "task": row.get("task", ""),
                "first_talk": first_user_turn(row.get("history")),
            }
            dst.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    print("wrote {} chitchat profiles to {}".format(count, args.output))


if __name__ == "__main__":
    main()
