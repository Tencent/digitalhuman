# SAGE Evaluation Suites: Chit Chat & Challenging Supportive Dialogue

Two evaluation suites for empathetic dialogue, built on the
[SAGE (Sentient Agent as a Judge)](https://github.com/Tencent/digitalhuman/tree/main/SAGE) framework.
The simulated user tracks an `emo_point` (0-100) emotion trajectory across a multi-turn
conversation; the final emotion score is the evaluation metric.

- **challenging** — 100 supportive-dialogue scenarios with a hidden user goal
  (8 goal types), a negative-leaning persona and no explicit statement of the need.
  This is the Sentient-Benchmark setting used by RLVER.
- **chitchat** — 100 casual-conversation scenarios without a hidden goal; the user
  waits for the NPC to raise topics and responds naturally.

Both suites follow the official SAGE repository layout: `profile/*.jsonl`,
`simulator_response.py`, `npc_response.py`, `test_npc.py` and `build_profile*.py`.
All scripts and data are sanitized: no credentials, internal hosts or absolute paths.

## Leaderboard

Sentient scores using DeepSeek-V3 as the sentient agent, alongside Arena rankings.
The last two rows are local 2026-02 rebuttal measurements of GPT-5 (not part of the
original leaderboard ranking); `benchmark` = challenging suite, `chat` = chitchat suite.

| Model | Date | Rank | Score | Success | Failure | Arena Rank | Arena Score | Source |
|---|---|---|---|---|---|---|---|---|
| Gemini2.5-Pro-Preview | 2025-06-05 | 1 | 82.4 | 55 | 4 | 1 | 1476 | official |
| GPT-4o | 2025-03-26 | 2 | 79.9 | 51 | 4 | 3 | 1417 | official |
| GPT-4.1 | 2025-04-14 | 3 | 68.2 | 35 | 13 | 9 | 1377 | official |
| Gemini2.5-Flash-Think | 2025-05-20 | 4 | 66.1 | 39 | 14 | 3 | 1420 | official |
| o3 | 2025-04-16 | 5 | 62.7 | 32 | 14 | 3 | 1420 | official |
| GPT-4.5-Preview | 2025-02-27 | 6 | 62.7 | 23 | 15 | 6 | 1406 | official |
| Claude4.0-Think | 2025-05-14 | 7 | 61.8 | 22 | 17 | 22 | 1339 | official |
| Claude3.7-Think | 2025-02-24 | 8 | 61.3 | 23 | 19 | 33 | 1307 | official |
| Doubao-1.5-Pro-Think | 2025-04-28 | 9 | 61.2 | 29 | 20 | - | - | official |
| Hunyuan-TurboS | 2025-04-16 | 10 | 58.9 | 23 | 21 | 9 | 1366 | official |
| Claude3.7 | 2025-02-24 | 11 | 54.8 | 19 | 24 | 37 | 1300 | official |
| DeepSeek-V3-0324 | 2025-03-24 | 12 | 54.4 | 19 | 23 | 9 | 1377 | official |
| Claude4.0 | 2025-05-23 | 13 | 53.8 | 16 | 64 | - | - | official |
| DeepSeek-R1 | 2025-01-21 | 14 | 53.7 | 31 | 28 | 11 | 1366 | official |
| Qwen3-235B-A22B | 2025-04-29 | 15 | 53.7 | 20 | 22 | 13 | 1356 | official |
| QwQ-32B | 2025-03-06 | 16 | 44.3 | 18 | 40 | 25 | 1324 | official |
| o4-mini | 2025-04-16 | 17 | 35.9 | 10 | 48 | 11 | 1357 | official |
| Llama3.3-70B | 2024-12-06 | 18 | 33.3 | 7 | 47 | 65 | 1265 | official |
| o1 | 2024-12-17 | 19 | 29.0 | 5 | 51 | 22 | 1343 | official |
| Qwen2.5-72B | 2024-09-19 | 20 | 19.1 | 4 | 70 | 64 | 1265 | official |
| GPT-5 (2026-02 rebuttal, benchmark) | 2026-02-22 | n/a | 50.2 | 14 | 23 | - | - | local_rebuttal |
| GPT-5 (2026-02 rebuttal, chat) | 2026-02-25 | n/a | 59.3 | 17 | 15 | - | - | local_rebuttal |

## Directory Layout

```
EVAL_SUITES.md             this file
../LICENSE.txt             repository license
requirements.txt           Python dependencies
run_eval.sh / run_eval.py  one-click evaluation entry
llm_api.py                 OpenAI-compatible API adapter
api_config.example.json    API config template (copy to api_config.json, never commit it)
compute_statistics.py      rebuild the emotion-score table
chitchat/                  100 chitchat scenarios + official-format scripts
challenging/               100 supportive-dialogue scenarios + official-format scripts
  profile/simulator_profile.jsonl                  (without first_talk)
  profile/simulator_profile_withfirsttalk.jsonl    (with preset opening line)
tools/                     profile conversion and leaderboard export helpers
dataset/deepseek-v3_based_simulator/              GPT-5 result dialogues
results/                   score table and leaderboard CSV
```

## Quick Start

```bash
pip install -r requirements.txt
cp api_config.example.json api_config.json   # fill in simulator and npc endpoints
bash run_eval.sh challenging                # or: chitchat / all
```

`api_config.json` has two roles: `simulator` (the LLM playing the user / computing
emotion changes) and `npc` (the model under test). Both can be overridden with
`SAGE_SIM_*` / `SAGE_NPC_*` environment variables. Results are written to
`eval_results/<suite>_<model>.jsonl` and summarized into
`eval_results/emotion_statistics.csv`.

```bash
python3 run_eval.py --suite all --config api_config.json --limit 5 --dry-run
```

The evaluation loop matches the official `test_npc.py`: 100 profiles, at most 10
rounds, preset `first_talk` for the first turn, and termination on goodbye or
`emo_point >= 100 / < 10`. Interrupted runs resume by skipping completed ids.

## Data Format

Profile line (both suites, official SAGE schema):

```
id, player, scene, main_cha, cha_group, task, first_talk
```

Result line (in `dataset/`):

```
id, emo_point, emo_state, target, player, scene, character, topic, task, history
```

`history` contains per-turn user messages with `emotion-point` and `planning`
(`activity`, `TargetCompletion`, `content`, `analyse`, `change`), i.e. the
interpretable emotion trajectory of the sentient agent.

## Reproducing the GPT-5 Numbers

- `dataset/deepseek-v3_based_simulator/gpt-5_result.jsonl` — 100 challenging dialogues, mean 50.2.
- `dataset/deepseek-v3_based_simulator/gpt-5_chat_result.jsonl` — 94 chitchat dialogues, mean 59.3.
- `results/emotion_statistics.csv` — per-file means, goal-type breakdown and emotion-state distribution.
- `results/leaderboard_with_gpt5.csv` — the leaderboard above in CSV form.

## Notes

- The chitchat suite was reconstructed from local evaluation results and converted
  to the official profile schema; it contains 100 scenarios.
- The challenging suite uses the official 100 SAGE profiles (initial `emo_point=40`).
  A stricter `hard` difficulty variant (initial 30, caustic persona) exists in the
  RLVER training simulator but is not part of this release.
- No API keys, internal endpoints or machine-specific paths are included.

## Citation

- SAGE: *Sentient Agent as a Judge: Evaluating Higher-Order Social Cognition in LLMs* (arXiv:2505.02847).
- RLVER: *Reinforcement Learning with Verifiable Emotion Rewards for Empathetic Agents* (arXiv:2507.03112).

Licensed under the terms of `LICENSE.txt` in the repository root.
