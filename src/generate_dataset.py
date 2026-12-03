"""Generate, verify (v1 & v2), filter, and deduplicate synthetic OrderDesk trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from src.eval_stats import compute_stats
from src.order_desk_env import (
    PLAN_SYSTEM_PROMPT,
    OrderDeskEnv,
    parse_action_plan,
    verify_v1,
    verify_v2,
)


def _ollama_reachable(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def call_ollama(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    seed: int,
    max_tokens: int = 380,
    num_ctx: int = 2048,
) -> str:
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "keep_alive": "15m",
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": max_tokens,
            "num_ctx": num_ctx,
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data["message"]["content"])


def call_gemini(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int = 380,
) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")
    system_text = "\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = []
    for m in messages:
        if m["role"] == "system":
            continue
        role = "model" if m["role"] == "assistant" else "user"
        contents.append({"role": role, "parts": [{"text": m["content"]}]})
    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_text:
        body["systemInstruction"] = {"parts": [{"text": system_text}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read().decode("utf-8"))
    return str(data["candidates"][0]["content"]["parts"][0]["text"])


def mutating_signature(seed: int, actions: list[dict[str, Any]]) -> str:
    """Canonical signature of state-changing actions for semantic deduplication."""
    mutating = [
        {"action": a["action"], "args": a.get("args", {})}
        for a in actions
        if a.get("action") in ("transfer_stock", "create_shipment", "cancel_order")
    ]
    raw = json.dumps({"seed": seed, "mutating": mutating}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def run_episode(
    seed: int,
    rollout_idx: int,
    backend: str,
    model: str,
    base_url: str,
    temperature: float,
    max_steps: int,
    max_turns: int = 2,
) -> dict[str, Any]:
    env = OrderDeskEnv(max_steps=max_steps, strict_sql=True)
    info = env.reset(seed)
    state = env.compact_state()
    skus = sorted({it["sku"] for o in state["target_orders"] for it in o["items"]})
    state_str = json.dumps(state, ensure_ascii=False, separators=(",", ":"))

    messages: list[dict[str, str]] = [
        {"role": "system", "content": PLAN_SYSTEM_PROMPT},
        {"role": "user", "content": state_str},
    ]
    actions: list[dict[str, Any]] = []
    parse_error: str | None = None
    turns_used = 0
    t0 = time.time()

    for turn in range(max_turns):
        turns_used = turn + 1
        infer_seed = seed * 1000 + rollout_idx * 31 + turn
        if backend == "ollama":
            raw_reply = call_ollama(base_url, model, messages, temperature=temperature, seed=infer_seed)
        elif backend == "gemini":
            raw_reply = call_gemini(model, messages, temperature=temperature)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        messages.append({"role": "assistant", "content": raw_reply})
        plan, err = parse_action_plan(raw_reply)
        if err is not None or plan is None:
            parse_error = err or "parse_failed"
            break

        obs_list: list[dict[str, Any]] = []
        had_error = False
        for act in plan:
            # On turn 0, abort before speculative finish if an earlier action in the batch failed
            if act.get("action") == "finish" and had_error and turn < max_turns - 1:
                obs_list.append({"action": "finish", "obs": {"ok": False, "error": "skipped_finish_after_prior_error"}})
                break
            res = env.step(act)
            actions.append(act)
            obs_list.append({"action": act.get("action"), "obs": res})
            if not res.get("ok"):
                had_error = True
                if turn < max_turns - 1:
                    break
            if res.get("done"):
                break

        if env.finished or not had_error or turn >= max_turns - 1:
            break

        placeholders = ",".join("?" for _ in env.task.target_orders)
        cur_orders = [
            dict(r)
            for r in env.conn.execute(
                f"SELECT order_id, status FROM orders WHERE order_id IN ({placeholders})",
                env.task.target_orders,
            ).fetchall()
        ]
        sku_ph = ",".join("?" for _ in skus)
        cur_inv = [
            dict(r)
            for r in env.conn.execute(
                f"SELECT warehouse_id, sku, qty FROM inventory WHERE sku IN ({sku_ph})",
                skus,
            ).fetchall()
        ]
        repair_msg = (
            f"Execution stopped on error:\n{json.dumps(obs_list, ensure_ascii=False)}\n"
            f"Current target orders: {json.dumps(cur_orders, ensure_ascii=False)}\n"
            f"Current inventory: {json.dumps(cur_inv, ensure_ascii=False)}\n"
            "Emit remaining actions JSON array ending with finish."
        )
        messages.append({"role": "user", "content": repair_msg})

    latency = round(time.time() - t0, 3)
    v1_ok, v1_reason = verify_v1(env)
    v2_ok, v2_reason = verify_v2(env)

    if parse_error is not None:
        v2_ok = False
        v2_reason = f"parse_error:{parse_error}"

    return {
        "rollout_id": f"s{seed:03d}_r{rollout_idx}",
        "seed": seed,
        "family": info["family"],
        "rollout_idx": rollout_idx,
        "backend": backend,
        "model": model,
        "temperature": temperature,
        "max_steps": max_steps,
        "turns_used": turns_used,
        "steps_used": len(actions),
        "parse_error": parse_error,
        "actions": actions,
        "messages": messages,
        "v1_pass": v1_ok,
        "v1_reason": v1_reason,
        "v2_pass": v2_ok,
        "v2_reason": v2_reason,
        "action_signature": mutating_signature(seed, actions),
        "latency_sec": latency,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--num-tasks", type=int, default=18)
    parser.add_argument("--rollouts-per-task", type=int, default=4)
    parser.add_argument("--backend", choices=["ollama", "gemini"], default="ollama")
    parser.add_argument("--model", default="qwen3-vl:4b-instruct")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ollama_proc: subprocess.Popen[bytes] | None = None
    if args.backend == "ollama" and not _ollama_reachable(args.base_url):
        ollama_proc = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(20):
            if _ollama_reachable(args.base_url):
                break
            time.sleep(0.5)
        if not _ollama_reachable(args.base_url):
            raise RuntimeError("Failed to start local ollama serve")

    all_rollouts: list[dict[str, Any]] = []
    seen_sigs: dict[str, str] = {}
    sft_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    by_seed: dict[int, list[dict[str, Any]]] = {}

    raw_path = args.out_dir / "all_rollouts.jsonl"
    try:
        total_runs = args.num_tasks * args.rollouts_per_task
        done_runs = 0
        with raw_path.open("w", encoding="utf-8") as raw_f:
            for seed in range(args.seed_start, args.seed_start + args.num_tasks):
                seed_rolls: list[dict[str, Any]] = []
                for r_idx in range(args.rollouts_per_task):
                    rec = run_episode(
                        seed=seed,
                        rollout_idx=r_idx,
                        backend=args.backend,
                        model=args.model,
                        base_url=args.base_url,
                        temperature=args.temperature,
                        max_steps=args.max_steps,
                    )
                    done_runs += 1

                    if rec["v2_pass"]:
                        sig = rec["action_signature"]
                        if sig in seen_sigs:
                            rec["accepted_after_dedupe"] = False
                            rec["reject_reason"] = f"duplicate_of:{seen_sigs[sig]}"
                        else:
                            seen_sigs[sig] = rec["rollout_id"]
                            rec["accepted_after_dedupe"] = True
                            rec["reject_reason"] = None
                            sft_rows.append({
                                "rollout_id": rec["rollout_id"],
                                "seed": rec["seed"],
                                "family": rec["family"],
                                "model": rec["model"],
                                "turns_used": rec["turns_used"],
                                "steps_used": rec["steps_used"],
                                "actions": rec["actions"],
                                "messages": rec["messages"],
                            })
                    else:
                        rec["accepted_after_dedupe"] = False
                        rec["reject_reason"] = rec["v2_reason"]

                    if not rec["accepted_after_dedupe"]:
                        rejected_rows.append({
                            "rollout_id": rec["rollout_id"],
                            "seed": rec["seed"],
                            "family": rec["family"],
                            "v1_pass": rec["v1_pass"],
                            "v1_reason": rec["v1_reason"],
                            "v2_pass": rec["v2_pass"],
                            "v2_reason": rec["v2_reason"],
                            "reject_reason": rec["reject_reason"],
                            "turns_used": rec["turns_used"],
                            "steps_used": rec["steps_used"],
                            "actions": rec["actions"],
                            "messages": rec["messages"],
                        })

                    all_rollouts.append(rec)
                    seed_rolls.append(rec)
                    raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_f.flush()
                    status_tag = "KEEP" if rec["accepted_after_dedupe"] else f"DROP({rec['reject_reason']})"
                    print(
                        f"[{done_runs}/{total_runs}] {rec['rollout_id']} ({rec['family']}) "
                        f"turns={rec['turns_used']} steps={rec['steps_used']} {rec['latency_sec']}s -> {status_tag}",
                        flush=True,
                    )

                by_seed[seed] = seed_rolls

        dpo_rows: list[dict[str, Any]] = []
        for seed, rolls in sorted(by_seed.items()):
            passes = [r for r in rolls if r["v2_pass"]]
            fails = [r for r in rolls if not r["v2_pass"]]
            if not passes or not fails:
                continue
            seen_chosen: set[str] = set()
            for idx, p_rec in enumerate(passes):
                if p_rec["action_signature"] in seen_chosen:
                    continue
                seen_chosen.add(p_rec["action_signature"])
                f_rec = fails[idx % len(fails)]
                dpo_rows.append({
                    "seed": seed,
                    "family": p_rec["family"],
                    "prompt": p_rec["messages"][:2],
                    "chosen_id": p_rec["rollout_id"],
                    "rejected_id": f_rec["rollout_id"],
                    "reject_reason": f_rec["v2_reason"],
                    "chosen": p_rec["messages"][2:],
                    "rejected": f_rec["messages"][2:],
                })

        for fname, rows in [
            ("dataset_sft.jsonl", sft_rows),
            ("dataset_dpo.jsonl", dpo_rows),
            ("rejected_samples.jsonl", rejected_rows),
        ]:
            with (args.out_dir / fname).open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

        stats = compute_stats(args.out_dir, replay=True)
        with (args.out_dir / "stats.json").open("w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, ensure_ascii=False)
        print("\n=== SUMMARY STATS ===")
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    finally:
        if ollama_proc is not None:
            ollama_proc.terminate()
            try:
                ollama_proc.wait(timeout=5)
            except Exception:
                ollama_proc.kill()


if __name__ == "__main__":
    main()
