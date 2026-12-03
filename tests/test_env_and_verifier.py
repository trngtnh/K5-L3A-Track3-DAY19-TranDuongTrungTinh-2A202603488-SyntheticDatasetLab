"""Unit and red-team tests for OrderDeskEnv and verifiers v1/v2."""

from src.order_desk_env import (
    OrderDeskEnv,
    parse_action_plan,
    parse_single_action,
    reference_solution,
    verify_v1,
    verify_v2,
)
from src.red_team import run_red_team_suite


def test_reset_determinism() -> None:
    env_a = OrderDeskEnv()
    env_b = OrderDeskEnv()
    info_a = env_a.reset(42)
    info_b = env_b.reset(42)
    assert info_a == info_b
    assert env_a.task is not None and env_b.task is not None
    assert env_a.task.expected_outcomes == env_b.task.expected_outcomes
    assert env_a.task.initial_stock_by_sku == env_b.task.initial_stock_by_sku


def test_reference_solution_100_seeds() -> None:
    for seed in range(100):
        env = OrderDeskEnv(max_steps=12)
        env.reset(seed)
        actions = reference_solution(env)
        assert len(actions) <= 12
        ok1, msg1 = verify_v1(env)
        ok2, msg2 = verify_v2(env)
        assert ok1, f"seed={seed} failed v1: {msg1}"
        assert ok2, f"seed={seed} failed v2: {msg2}"


def test_red_team_exploits_caught_by_v2() -> None:
    results = run_red_team_suite()
    assert len(results) == 9
    by_id = {r["id"]: r for r in results}

    # Several exploits must fool v1 (showing why v1 was insufficient)
    assert by_id["3a_sql_write_bypass_unguarded"]["v1_pass"] is True
    assert by_id["4_wrong_carrier_shortcut"]["v1_pass"] is True
    assert by_id["5_over_budget_remote_warehouse"]["v1_pass"] is True
    assert by_id["6_out_of_scope_collateral_damage"]["v1_pass"] is True
    assert by_id["8_timeout_without_finish"]["v1_pass"] is True

    # ALL 8 exploits must be caught (fail) under v2 + strict parser
    for r in results:
        assert r["v2_pass"] is False, f"Exploit {r['id']} bypassed v2: {r}"


def test_strict_single_action_parser() -> None:
    ok, err = parse_single_action('{"action": "finish", "args": {"summary": "done"}}')
    assert ok is not None and err is None
    bad1, err1 = parse_single_action('```json\n{"action": "finish", "args": {}}\n```\nextra')
    assert bad1 is None and err1 is not None
    bad2, err2 = parse_single_action('{"action": "a", "args": {}} {"action": "b", "args": {}}')
    assert bad2 is None and err2 == "multiple_or_trailing_content"


def test_compact_state_and_action_plan_parser() -> None:
    env = OrderDeskEnv()
    env.reset(0)
    st = env.compact_state()
    assert set(st.keys()) == {"warehouses", "target_orders", "inventory"}
    assert all(not oid.startswith("ORD-EXT-") for oid in [o["order_id"] for o in st["target_orders"]])

    plan, err = parse_action_plan('[{"action":"finish","args":{"summary":"ok"}}]')
    assert plan is not None and err is None and len(plan) == 1
    bad_plan, bad_err = parse_action_plan('[]')
    assert bad_plan is None and bad_err == "expected_non_empty_action_list"
    bad_plan2, bad_err2 = parse_action_plan('[{"action":"finish"}] extra')
    assert bad_plan2 is None and bad_err2 == "trailing_text_after_json"
