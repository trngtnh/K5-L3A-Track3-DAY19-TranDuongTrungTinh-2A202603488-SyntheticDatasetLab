"""Recompute dataset statistics and optionally replay trajectories through verify_v1 and verify_v2."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from src.order_desk_env import OrderDeskEnv, verify_v1, verify_v2


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_stats(data_dir: Path, replay: bool = False) -> dict[str, Any]:
    all_rollouts = load_jsonl(data_dir / "all_rollouts.jsonl")
    sft_rows = load_jsonl(data_dir / "dataset_sft.jsonl")
    dpo_rows = load_jsonl(data_dir / "dataset_dpo.jsonl")
    rej_rows = load_jsonl(data_dir / "rejected_samples.jsonl")

    if replay:
        for r in all_rollouts:
            env = OrderDeskEnv(max_steps=r.get("max_steps", 12))
            env.reset(r["seed"])
            for act in r["actions"]:
                env.step(act)
            if r.get("parse_error"):
                # parse_error aborted rollout early; verify_v2 would fail either on unfinished or forbidden
                pass
            ok1, _ = verify_v1(env)
            ok2, _ = verify_v2(env)
            assert ok1 == r["v1_pass"], f"Replay v1 mismatch on {r['rollout_id']}: {ok1} vs {r['v1_pass']}"
            if not r.get("parse_error"):
                assert ok2 == r["v2_pass"], f"Replay v2 mismatch on {r['rollout_id']}: {ok2} vs {r['v2_pass']}"

    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"rollouts": 0, "v1_pass": 0, "v2_pass": 0, "kept_sft": 0})
    reject_reasons: Counter[str] = Counter()

    v1_pass_count = 0
    v2_pass_count = 0
    v1_only_leaked = 0

    for r in all_rollouts:
        by_seed[r["seed"]].append(r)
        fam = r["family"]
        by_family[fam]["rollouts"] += 1
        if r["v1_pass"]:
            v1_pass_count += 1
            by_family[fam]["v1_pass"] += 1
        if r["v2_pass"]:
            v2_pass_count += 1
            by_family[fam]["v2_pass"] += 1
        if r["v1_pass"] and not r["v2_pass"]:
            v1_only_leaked += 1
        if r["accepted_after_dedupe"]:
            by_family[fam]["kept_sft"] += 1
        else:
            reason = r.get("reject_reason") or r.get("v2_reason") or "unknown"
            bucket = reason.split(":")[0]
            reject_reasons[bucket] += 1

    tasks_total = len(by_seed)
    tasks_all_pass = 0
    tasks_all_fail = 0
    tasks_mixed = 0
    tasks_with_any_pass = 0
    for _, rolls in sorted(by_seed.items()):
        p = sum(1 for x in rolls if x["v2_pass"])
        if p > 0:
            tasks_with_any_pass += 1
        if p == len(rolls):
            tasks_all_pass += 1
        elif p == 0:
            tasks_all_fail += 1
        else:
            tasks_mixed += 1

    total = len(all_rollouts)
    stats = {
        "model": all_rollouts[0]["model"] if all_rollouts else None,
        "backend": all_rollouts[0].get("backend") if all_rollouts else None,
        "temperature": all_rollouts[0].get("temperature") if all_rollouts else None,
        "total_tasks": tasks_total,
        "rollouts_per_task": (total // tasks_total) if tasks_total else 0,
        "total_rollouts": total,
        "v1_pass": v1_pass_count,
        "v1_pass_rate": round(v1_pass_count / total, 4) if total else 0.0,
        "v2_pass": v2_pass_count,
        "v2_pass_rate": round(v2_pass_count / total, 4) if total else 0.0,
        "v1_only_leaked_caught_by_v2": v1_only_leaked,
        "kept_sft_after_dedupe": len(sft_rows),
        "duplicates_dropped": sum(1 for r in all_rollouts if r["v2_pass"] and not r["accepted_after_dedupe"]),
        "rejected_total": len(rej_rows),
        "dpo_pairs": len(dpo_rows),
        "tasks_with_any_v2_pass": tasks_with_any_pass,
        "tasks_mixed_pass_and_fail": tasks_mixed,
        "tasks_all_v2_pass": tasks_all_pass,
        "tasks_all_v2_fail": tasks_all_fail,
        "by_family": dict(by_family),
        "reject_reason_buckets": dict(reject_reasons.most_common()),
        "replay_verified": replay,
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--replay", action="store_true", help="Replay all action sequences in OrderDeskEnv and verify v1/v2 match")
    args = parser.parse_args()

    stats = compute_stats(args.data_dir, replay=args.replay)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
