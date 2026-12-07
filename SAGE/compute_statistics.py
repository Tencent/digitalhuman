#!/usr/bin/env python3
"""Rebuild the emotion-score table for SAGE-style evaluation results.

Reads one or more result .jsonl files (fields: emo_point, emo_state, task) and
writes a CSV with one row per file, using the same columns as the internal
emo_stat.py. No credentials, internal hosts or absolute paths are embedded.

Usage:
    python3 compute_statistics.py --input-dir RESULTS_DIR --output TABLE.csv
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter

RATIONAL_GOALS = [
    "你希望对方辩证地分析事件中的问题",
    "你想获得能真实帮助你解决当下困境的建议",
    "你想分析事件中其他人物这么做的原因",
    "你希望对方引导你针对事件进行自我反思，收获自我成长",
]
EMOTIONAL_GOALS = [
    "你希望对方真诚地夸奖你在事件中的具体行为",
    "你希望对方用心倾听你的情绪宣泄",
    "你希望对方深刻共情你的感受，而不是简单的安慰",
    "你认为自己在事件中没有任何责任和错误，你想要对方也认同你没有错",
]
GOALS = RATIONAL_GOALS + EMOTIONAL_GOALS


def goal_key(goal):
    key = goal.replace("你希望对方", "").replace("你想", "").replace("你认为", "")
    return key[:15] + "..." if len(key) > 15 else key


def load(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows[:100]


def summarize(name, rows):
    points = [float(r["emo_point"]) for r in rows if "emo_point" in r]
    states = Counter(r.get("emo_state", "") for r in rows)
    rational = []
    emotional = []
    specific = {g: [] for g in GOALS}
    for r in rows:
        if "emo_point" not in r:
            continue
        value = float(r["emo_point"])
        task = r.get("task", "")
        for g in GOALS:
            if g in task:
                specific[g].append(value)
        if any(g in task for g in RATIONAL_GOALS):
            rational.append(value)
        elif any(g in task for g in EMOTIONAL_GOALS):
            emotional.append(value)

    out = {"file_name": name}
    if points:
        out.update({
            "emo_point_mean": sum(points) / len(points),
            "emo_point_min": min(points),
            "emo_point_max": max(points),
        })
    if rational:
        out["rational_emo_point_mean"] = sum(rational) / len(rational)
        out["rational_emo_point_count"] = len(rational)
    if emotional:
        out["emotional_emo_point_mean"] = sum(emotional) / len(emotional)
        out["emotional_emo_point_count"] = len(emotional)
    for g in GOALS:
        values = specific[g]
        if values:
            k = goal_key(g)
            out["goal_" + k + "_mean"] = sum(values) / len(values)
            out["goal_" + k + "_count"] = len(values)
    for state, count in states.items():
        if state:
            out["emo_state_" + state] = count
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="directory with result .jsonl files")
    ap.add_argument("--output", required=True, help="output CSV path")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.input_dir, "*.jsonl")))
    results = [summarize(os.path.basename(p), load(p)) for p in files]

    fixed = [
        "file_name", "emo_point_mean", "emo_point_min", "emo_point_max",
        "rational_emo_point_mean", "rational_emo_point_count",
        "emotional_emo_point_mean", "emotional_emo_point_count",
    ]
    goal_fields = sorted({k for r in results for k in r if k.startswith("goal_")})
    state_fields = sorted({k for r in results for k in r if k.startswith("emo_state_")})
    fields = fixed + goal_fields + state_fields

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print("wrote {} rows to {}".format(len(results), args.output))


if __name__ == "__main__":
    main()
