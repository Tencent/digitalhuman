#!/usr/bin/env python3
"""Export the official SAGE leaderboard from README.md and append local GPT-5 results.

The official README table is parsed into a CSV; the two 2026-02 rebuttal results
(benchmark / chat) are appended with source='local_rebuttal' so that official
rows are not altered.

Usage:
    python3 build_leaderboard.py --readme README.md --output leaderboard.csv
"""
import argparse
import csv
import re

FIELDS = ["name", "date", "rank", "score", "success", "failure",
          "arena_rank", "arena_score", "source"]

GPT5_ROWS = [
    {
        "name": "GPT-5 (2026-02 rebuttal, benchmark)", "date": "2026-02-22",
        "rank": "n/a", "score": "50.2", "success": "14", "failure": "23",
        "arena_rank": "", "arena_score": "", "source": "local_rebuttal",
    },
    {
        "name": "GPT-5 (2026-02 rebuttal, chat)", "date": "2026-02-25",
        "rank": "n/a", "score": "59.3", "success": "17", "failure": "15",
        "arena_rank": "", "arena_score": "", "source": "local_rebuttal",
    },
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", required=True, help="official SAGE README.md")
    ap.add_argument("--output", required=True, help="output CSV path")
    args = ap.parse_args()

    with open(args.readme, "r", encoding="utf-8") as f:
        html = f.read()

    rows = []
    for block in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells = [re.sub(r"<[^>]+>", "", c).strip()
                 for c in re.findall(r"<td[^>]*>(.*?)</td>", block, re.S | re.I)]
        if len(cells) != 8 or cells[0] in ("Name", "Model", ""):
            continue
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", cells[1]):
            continue
        rows.append({
            "name": cells[0], "date": cells[1], "rank": cells[2],
            "score": cells[3], "success": cells[4], "failure": cells[5],
            "arena_rank": cells[6], "arena_score": cells[7],
            "source": "official_github",
        })

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows + GPT5_ROWS:
            writer.writerow(row)
    print("wrote {} official + {} GPT-5 rows to {}".format(
        len(rows), len(GPT5_ROWS), args.output))


if __name__ == "__main__":
    main()
