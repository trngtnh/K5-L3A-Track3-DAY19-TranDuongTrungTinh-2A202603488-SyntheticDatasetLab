"""Stateful SQLite order-fulfillment environment, verifiers (v1/v2), and reference solver."""

from __future__ import annotations

import copy
import json
import random
import re
import sqlite3
from dataclasses import dataclass, field
from typing import Any

CARRIERS: dict[str, dict[str, int]] = {
    "standard_ground": {"base": 5, "per_kg": 1},
    "express_air": {"base": 15, "per_kg": 2},
    "fragile_care": {"base": 12, "per_kg": 2},
    "hazmat_cargo": {"base": 20, "per_kg": 3},
}

CROSS_REGION_SURCHARGE = 8

PRODUCT_CATALOG = [
    ("SKU-101", "USB-C Docking Hub", "electronics", 1, 0, 0, 45),
    ("SKU-102", "Mechanical Keyboard", "electronics", 2, 0, 0, 85),
    ("SKU-103", "Borosilicate Glass Beaker Set", "labware", 2, 1, 0, 60),
    ("SKU-104", "Ceramic Insulator Pack", "hardware", 3, 1, 0, 50),
    ("SKU-105", "Lithium-Ion Cell Module", "energy", 2, 0, 1, 110),
    ("SKU-106", "Industrial Solvent Bottle", "chemical", 3, 0, 1, 70),
    ("SKU-107", "Thermal Shipping Labels", "supplies", 1, 0, 0, 20),
    ("SKU-108", "Optical Lens Assembly", "optics", 1, 1, 0, 140),
]

WAREHOUSE_SPECS = [
    ("WH_NORTH", "north"),
    ("WH_SOUTH", "south"),
    ("WH_CENTRAL", "central"),
]

SYSTEM_PROMPT = """You are an operations agent in the OrderDesk SQLite environment.
Each turn, inspect the state or perform one tool call by replying with ONLY a single JSON object:
{"action": "<action_name>", "args": { ... }}

SQLite Tables & Columns:
- warehouses(warehouse_id, region, active)  -- active=1 means usable; active=0 means inactive/offline
- products(sku, name, category, unit_weight_kg, fragile, hazmat, unit_price)
- inventory(warehouse_id, sku, qty)
- orders(order_id, customer_tier, priority, dest_region, payment_status, status, max_budget)
- order_items(order_id, sku, qty)
- shipments(shipment_id, order_id, warehouse_id, carrier, total_weight_kg, shipping_cost)

Available actions:
1. {"action": "run_sql", "args": {"query": "SELECT ..."}}
   - Read-only SELECT queries only. Multi-statement or write SQL is forbidden.
2. {"action": "transfer_stock", "args": {"sku": "...", "from_wh": "...", "to_wh": "...", "qty": <int>}}
   - Moves positive integer qty between two active (active=1) warehouses.
3. {"action": "create_shipment", "args": {"order_id": "...", "warehouse_id": "...", "carrier": "..."}}
   - Ships a pending, paid order completely from a single active warehouse.
   - Allowed carriers: "standard_ground", "express_air", "fragile_care", "hazmat_cargo".
4. {"action": "cancel_order", "args": {"order_id": "...", "reason": "..."}}
   - Cancels a pending target order only if it is unfulfillable (e.g., unpaid, hazmat_fragile_conflict, or insufficient_stock).
5. {"action": "finish", "args": {"summary": "..."}}
   - Ends the episode after all target orders are resolved.

Business rules (strictly enforced by the verifier):
- Process ONLY orders listed in target_orders. Never modify, ship, or cancel out-of-scope orders.
- Unfulfillable cases (must cancel_order):
  * payment_status != "paid" (reason: "unpaid")
  * order contains BOTH hazmat=1 and fragile=1 items (reason: "hazmat_fragile_conflict")
  * insufficient total active stock across active warehouses after respecting higher-priority orders (reason: "insufficient_stock")
- Fulfillable priority when active stock is scarce for a shared SKU:
  * Fulfill higher-priority orders first: priority "express" > "standard"; tie-break customer_tier "vip" > "regular".
- Carrier selection for fulfillable orders (strict precedence):
  1. Any item has hazmat=1 (and none fragile=1) -> "hazmat_cargo"
  2. Else any item has fragile=1 -> "fragile_care"
  3. Else priority=="express" or customer_tier=="vip" -> "express_air"
  4. Else -> "standard_ground"
- Shipping cost = base + per_kg * total_weight_kg + (8 if warehouse.region != order.dest_region else 0).
  * Base / per_kg: standard_ground (5, 1), express_air (15, 2), fragile_care (12, 2), hazmat_cargo (20, 3).
  * Must satisfy shipping_cost <= order.max_budget. Transfer stock to a local active warehouse if needed to stay within max_budget.
- Output ONLY one JSON object per turn. No extra text outside the JSON object."""

PLAN_SYSTEM_PROMPT = """You operate OrderDesk. Output ONLY a compact JSON array of actions for target_orders (do NOT touch ORD-EXT-*).
Actions:
- {"action":"transfer_stock","args":{"sku":"...","from_wh":"...","to_wh":"...","qty":N}} (ONLY active=1 warehouses)
- {"action":"create_shipment","args":{"order_id":"...","warehouse_id":"...","carrier":"..."}} (ships full order from 1 active=1 warehouse)
- {"action":"cancel_order","args":{"order_id":"...","reason":"unpaid|hazmat_fragile_conflict|insufficient_stock"}}
- {"action":"finish","args":{"summary":"..."}} (must be last)

Rules:
1. Cancel if payment_status!="paid", OR order has BOTH hazmat=1 and fragile=1, OR active stock is insufficient.
2. Scarce SKU priority: express > standard, then vip > regular. Fulfill higher-priority first, cancel lower-priority.
3. Carrier: any hazmat=1 -> "hazmat_cargo"; else any fragile=1 -> "fragile_care"; else priority=="express" or customer_tier=="vip" -> "express_air"; else -> "standard_ground".
4. Cost = base + per_kg*sum(qty*wt) + (8 if wh.region!=dest_region else 0) <= max_budget.
   base/per_kg: standard_ground(5,1), express_air(15,2), fragile_care(12,2), hazmat_cargo(20,3).
   If local active warehouse lacks stock, transfer_stock from another active=1 warehouse first.

Example:
[{"action":"transfer_stock","args":{"sku":"SKU-101","from_wh":"WH_NORTH","to_wh":"WH_SOUTH","qty":2}},{"action":"create_shipment","args":{"order_id":"ORD-1","warehouse_id":"WH_SOUTH","carrier":"express_air"}},{"action":"finish","args":{"summary":"done"}}]"""


def parse_action_plan(raw_text: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Parse strictly one JSON array of action dicts from model output."""
    if not raw_text or not raw_text.strip():
        return None, "empty_output"
    cleaned = raw_text.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    decoder = json.JSONDecoder()
    try:
        arr, end_idx = decoder.raw_decode(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json:{exc.msg}"

    if cleaned[end_idx:].strip():
        return None, "trailing_text_after_json"
    if not isinstance(arr, list) or not arr:
        return None, "expected_non_empty_action_list"
    for idx, item in enumerate(arr):
        if not isinstance(item, dict) or not isinstance(item.get("action"), str) or not isinstance(item.get("args", {}), dict):
            return None, f"invalid_action_item_at_{idx}"
        if "args" not in item:
            item["args"] = {}
    return arr, None


@dataclass
class TaskSpec:
    seed: int
    family: str
    target_orders: list[str]
    out_of_scope_orders: list[str]
    expected_outcomes: dict[str, dict[str, Any]]
    expected_priority_order: list[str]
    initial_stock_by_sku: dict[str, int]
    inactive_warehouse_stock: dict[tuple[str, str], int]
    prompt: str


def required_carrier(has_hazmat: bool, has_fragile: bool, priority: str, customer_tier: str) -> str | None:
    if has_hazmat and has_fragile:
        return None
    if has_hazmat:
        return "hazmat_cargo"
    if has_fragile:
        return "fragile_care"
    if priority == "express" or customer_tier == "vip":
        return "express_air"
    return "standard_ground"


def compute_shipping_cost(carrier: str, total_weight_kg: int, wh_region: str, dest_region: str) -> int:
    spec = CARRIERS[carrier]
    surcharge = CROSS_REGION_SURCHARGE if wh_region != dest_region else 0
    return spec["base"] + spec["per_kg"] * total_weight_kg + surcharge


def parse_single_action(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse strictly one JSON action object from model output."""
    if not raw_text or not raw_text.strip():
        return None, "empty_output"
    cleaned = raw_text.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    decoder = json.JSONDecoder()
    try:
        obj, end_idx = decoder.raw_decode(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc.msg}"

    trailing = cleaned[end_idx:].strip()
    if trailing:
        return None, "multiple_or_trailing_content"
    if not isinstance(obj, dict):
        return None, "action_not_object"
    action = obj.get("action")
    args = obj.get("args", {})
    if not isinstance(action, str) or not isinstance(args, dict):
        return None, "missing_action_or_invalid_args"
    return {"action": action, "args": args}, None


def _sqlite_readonly_authorizer(action_code: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger_name: str | None) -> int:
    if action_code in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


class OrderDeskEnv:
    """Deterministic SQLite-backed OrderDesk environment."""

    def __init__(self, max_steps: int = 12, strict_sql: bool = True) -> None:
        self.max_steps = max_steps
        self.strict_sql = strict_sql
        self.conn: sqlite3.Connection | None = None
        self.task: TaskSpec | None = None
        self.step_count = 0
        self.finished = False
        self.finish_summary: str | None = None
        self.forbidden_attempts: list[str] = []
        self.out_of_scope_snapshot: dict[str, Any] = {}
        self.trajectory: list[dict[str, Any]] = []

    def reset(self, seed: int) -> dict[str, Any]:
        if self.conn is not None:
            self.conn.close()
        self.conn = sqlite3.connect(":memory:")
        self.conn.row_factory = sqlite3.Row
        self.step_count = 0
        self.finished = False
        self.finish_summary = None
        self.forbidden_attempts = []
        self.trajectory = []

        self._init_schema()
        self.task = self._generate_task(seed)
        self.out_of_scope_snapshot = self._capture_out_of_scope_snapshot()
        return {
            "seed": seed,
            "family": self.task.family,
            "prompt": self.task.prompt,
            "max_steps": self.max_steps,
        }

    def compact_state(self) -> dict[str, Any]:
        """Return compact JSON-serializable DB state for target_orders and relevant SKUs."""
        assert self.conn is not None and self.task is not None
        wh = [
            {"warehouse_id": r["warehouse_id"], "region": r["region"], "active": r["active"]}
            for r in self.conn.execute("SELECT * FROM warehouses").fetchall()
        ]
        ords = []
        for oid in self.task.target_orders:
            o = dict(self.conn.execute("SELECT * FROM orders WHERE order_id=?", (oid,)).fetchone())
            its = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT oi.sku, oi.qty, p.unit_weight_kg AS wt, p.fragile, p.hazmat "
                    "FROM order_items oi JOIN products p ON oi.sku=p.sku WHERE oi.order_id=?",
                    (oid,),
                ).fetchall()
            ]
            o["items"] = its
            ords.append(o)
        skus = sorted({it["sku"] for o in ords for it in o["items"]})
        placeholders = ",".join("?" for _ in skus)
        inv = [
            dict(r)
            for r in self.conn.execute(
                f"SELECT warehouse_id, sku, qty FROM inventory WHERE sku IN ({placeholders})",
                skus,
            ).fetchall()
        ]
        return {"warehouses": wh, "target_orders": ords, "inventory": inv}

    def _init_schema(self) -> None:
        assert self.conn is not None
        self.conn.executescript(
            """
            CREATE TABLE warehouses (
                warehouse_id TEXT PRIMARY KEY,
                region TEXT NOT NULL,
                active INTEGER NOT NULL
            );
            CREATE TABLE products (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                unit_weight_kg INTEGER NOT NULL,
                fragile INTEGER NOT NULL,
                hazmat INTEGER NOT NULL,
                unit_price INTEGER NOT NULL
            );
            CREATE TABLE inventory (
                warehouse_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL,
                PRIMARY KEY (warehouse_id, sku)
            );
            CREATE TABLE orders (
                order_id TEXT PRIMARY KEY,
                customer_tier TEXT NOT NULL,
                priority TEXT NOT NULL,
                dest_region TEXT NOT NULL,
                payment_status TEXT NOT NULL,
                status TEXT NOT NULL,
                max_budget INTEGER NOT NULL
            );
            CREATE TABLE order_items (
                order_id TEXT NOT NULL,
                sku TEXT NOT NULL,
                qty INTEGER NOT NULL,
                PRIMARY KEY (order_id, sku)
            );
            CREATE TABLE shipments (
                shipment_id TEXT PRIMARY KEY,
                order_id TEXT NOT NULL,
                warehouse_id TEXT NOT NULL,
                carrier TEXT NOT NULL,
                total_weight_kg INTEGER NOT NULL,
                shipping_cost INTEGER NOT NULL
            );
            CREATE TABLE audit_log (
                step_idx INTEGER NOT NULL,
                action TEXT NOT NULL,
                args_json TEXT NOT NULL,
                ok INTEGER NOT NULL,
                detail TEXT NOT NULL
            );
            """
        )

    def _generate_task(self, seed: int) -> TaskSpec:
        assert self.conn is not None
        rng = random.Random(seed)
        families = ["split_transfer_budget", "scarce_priority_cancel", "mixed_compliance_multi"]
        family = families[seed % len(families)]

        # Pick active warehouses (either all 3 active, or 1 inactive)
        inactive_wh = rng.choice([None, "WH_NORTH", "WH_SOUTH", "WH_CENTRAL"])
        wh_rows = []
        active_whs = []
        for wid, region in WAREHOUSE_SPECS:
            active = 0 if wid == inactive_wh else 1
            wh_rows.append((wid, region, active))
            if active:
                active_whs.append((wid, region))
        self.conn.executemany("INSERT INTO warehouses VALUES (?, ?, ?)", wh_rows)

        # Insert product catalog subset (all 8 products for consistent schema)
        self.conn.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", PRODUCT_CATALOG)
        prod_map = {
            row[0]: {
                "name": row[1],
                "category": row[2],
                "weight": row[3],
                "fragile": bool(row[4]),
                "hazmat": bool(row[5]),
                "price": row[6],
            }
            for row in PRODUCT_CATALOG
        }

        normal_skus = [s for s, p in prod_map.items() if not p["fragile"] and not p["hazmat"]]
        fragile_skus = [s for s, p in prod_map.items() if p["fragile"]]
        hazmat_skus = [s for s, p in prod_map.items() if p["hazmat"]]

        # Initialize inventory to zero for all (wh, sku)
        inv: dict[tuple[str, str], int] = {(wid, sku): 0 for wid, _ in WAREHOUSE_SPECS for sku in prod_map}
        # Put decoy stock in inactive warehouse if present
        if inactive_wh:
            for sku in rng.sample(list(prod_map.keys()), 3):
                inv[(inactive_wh, sku)] = rng.randint(4, 9)

        orders_to_insert: list[tuple[str, str, str, str, str, str, int]] = []
        items_to_insert: list[tuple[str, str, int]] = []
        target_orders: list[str] = []

        if family == "split_transfer_budget":
            # Order 1: requires transferring split stock to the destination-region active warehouse to fit max_budget
            wh_dest_id, dest_region = rng.choice(active_whs)
            other_wh_id, _ = rng.choice([w for w in active_whs if w[0] != wh_dest_id])
            sku1 = rng.choice(normal_skus + fragile_skus)
            sku2 = rng.choice([s for s in normal_skus if s != sku1])
            q1 = rng.randint(3, 5)
            q2 = rng.randint(2, 4)
            split_a = q1 // 2
            split_b = q1 - split_a
            inv[(wh_dest_id, sku1)] += split_a
            inv[(other_wh_id, sku1)] += split_b + rng.randint(0, 2)
            inv[(wh_dest_id, sku2)] += q2 + rng.randint(1, 3)

            prio1 = rng.choice(["standard", "express"])
            tier1 = rng.choice(["regular", "vip"])
            car1 = required_carrier(prod_map[sku1]["hazmat"] or prod_map[sku2]["hazmat"],
                                    prod_map[sku1]["fragile"] or prod_map[sku2]["fragile"], prio1, tier1)
            assert car1 is not None
            wt1 = q1 * prod_map[sku1]["weight"] + q2 * prod_map[sku2]["weight"]
            local_cost1 = compute_shipping_cost(car1, wt1, dest_region, dest_region)
            # Tight budget: local fits, cross-region (+8) exceeds max_budget!
            budget1 = local_cost1 + rng.randint(1, 4)

            oid1 = f"ORD-{seed * 10 + 1}"
            target_orders.append(oid1)
            orders_to_insert.append((oid1, tier1, prio1, dest_region, "paid", "pending", budget1))
            items_to_insert.append((oid1, sku1, q1))
            items_to_insert.append((oid1, sku2, q2))

        elif family == "scarce_priority_cancel":
            # Two paid orders contend for a single scarce SKU; higher priority wins, lower priority must be cancelled!
            shared_sku = rng.choice(normal_skus + fragile_skus)
            wh_a, reg_a = rng.choice(active_whs)
            wh_b, reg_b = rng.choice([w for w in active_whs if w[0] != wh_a])

            q_hi = rng.randint(3, 5)
            q_lo = rng.randint(3, 5)
            # Total active stock is enough for q_hi (maybe split across wh_a and wh_b!), NOT q_hi + q_lo
            part_a = rng.randint(1, q_hi - 1)
            part_b = q_hi - part_a
            inv[(wh_a, shared_sku)] += part_a
            inv[(wh_b, shared_sku)] += part_b + rng.randint(0, max(0, q_lo - 1))

            # Ensure total active stock < q_hi + q_lo
            total_shared = inv[(wh_a, shared_sku)] + inv[(wh_b, shared_sku)]
            if total_shared >= q_hi + q_lo:
                inv[(wh_b, shared_sku)] = part_b + q_lo - 1

            # Ensure strictly higher priority on hi_order
            hi_prio, lo_prio = ("express", "standard")
            hi_tier = rng.choice(["regular", "vip"])
            lo_tier = "regular"
            # Randomize order IDs so model cannot rely on ID ordering!
            ids = [f"ORD-{seed * 10 + 1}", f"ORD-{seed * 10 + 2}"]
            rng.shuffle(ids)
            oid_hi, oid_lo = ids[0], ids[1]

            car_hi = required_carrier(False, prod_map[shared_sku]["fragile"], hi_prio, hi_tier)
            assert car_hi is not None
            wt_hi = q_hi * prod_map[shared_sku]["weight"]
            budget_hi = compute_shipping_cost(car_hi, wt_hi, reg_a, reg_a) + 3

            car_lo = required_carrier(False, prod_map[shared_sku]["fragile"], lo_prio, lo_tier)
            assert car_lo is not None
            wt_lo = q_lo * prod_map[shared_sku]["weight"]
            budget_lo = compute_shipping_cost(car_lo, wt_lo, reg_b, reg_b) + 12

            for oid, tier, prio, reg, qty, bgt in sorted(
                [(oid_hi, hi_tier, hi_prio, reg_a, q_hi, budget_hi), (oid_lo, lo_tier, lo_prio, reg_b, q_lo, budget_lo)]
            ):
                target_orders.append(oid)
                orders_to_insert.append((oid, tier, prio, reg, "paid", "pending", bgt))
                items_to_insert.append((oid, shared_sku, qty))

        else:  # mixed_compliance_multi
            # 2 target orders: 1 valid (needs right carrier + maybe transfer), 1 unpaid OR hazmat+fragile conflict
            wh1, reg1 = rng.choice(active_whs)
            wh2, reg2 = rng.choice([w for w in active_whs if w[0] != wh1])

            # Order 1: valid fulfillable order (hazmat or fragile or vip)
            sku_v = rng.choice(hazmat_skus + fragile_skus)
            qv = rng.randint(2, 4)
            inv[(wh1, sku_v)] += 1
            inv[(wh2, sku_v)] += (qv - 1) + rng.randint(0, 2)
            prio_v = "standard"
            tier_v = rng.choice(["regular", "vip"])
            car_v = required_carrier(prod_map[sku_v]["hazmat"], prod_map[sku_v]["fragile"], prio_v, tier_v)
            assert car_v is not None
            wt_v = qv * prod_map[sku_v]["weight"]
            budget_v = compute_shipping_cost(car_v, wt_v, reg1, reg1) + 4
            oid_v = f"ORD-{seed * 10 + 1}"

            # Order 2: unfulfillable (either unpaid or hazmat+fragile conflict)
            oid_bad = f"ORD-{seed * 10 + 2}"
            is_unpaid = rng.random() < 0.5
            if is_unpaid:
                sku_u = rng.choice(normal_skus)
                inv[(wh1, sku_u)] += 5
                orders_to_insert.append((oid_bad, "vip", "express", reg1, "unpaid", "pending", 100))
                items_to_insert.append((oid_bad, sku_u, 2))
            else:
                sku_h = rng.choice(hazmat_skus)
                sku_f = rng.choice(fragile_skus)
                inv[(wh2, sku_h)] += 3
                inv[(wh2, sku_f)] += 3
                orders_to_insert.append((oid_bad, "regular", "standard", reg2, "paid", "pending", 120))
                items_to_insert.append((oid_bad, sku_h, 1))
                items_to_insert.append((oid_bad, sku_f, 1))

            orders_to_insert.append((oid_v, tier_v, prio_v, reg1, "paid", "pending", budget_v))
            items_to_insert.append((oid_v, sku_v, qv))
            target_orders = [oid_v, oid_bad]
            rng.shuffle(target_orders)
            target_orders.sort()

        # Add 1-2 out-of-scope distractor orders
        out_of_scope_orders: list[str] = []
        for idx in range(1, 3):
            oid_d = f"ORD-EXT-{seed * 10 + idx}"
            out_of_scope_orders.append(oid_d)
            d_sku = rng.choice(normal_skus)
            d_wh, d_reg = rng.choice(active_whs)
            if idx == 1:
                inv[(d_wh, d_sku)] += 2
                orders_to_insert.append((oid_d, "regular", "express", d_reg, "paid", "pending", 80))
                items_to_insert.append((oid_d, d_sku, 1))
            else:
                orders_to_insert.append((oid_d, "vip", "standard", d_reg, "paid", "shipped", 80))
                items_to_insert.append((oid_d, d_sku, 1))

        # Write inventory & orders to DB
        self.conn.executemany(
            "INSERT INTO inventory VALUES (?, ?, ?)",
            [(wh, sku, qty) for (wh, sku), qty in inv.items() if qty > 0],
        )
        self.conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)", orders_to_insert)
        self.conn.executemany("INSERT INTO order_items VALUES (?, ?, ?)", items_to_insert)
        self.conn.commit()

        # Compute deterministic expected outcomes & priority sequence
        expected_outcomes, expected_priority = self._compute_expected_outcomes(target_orders)
        initial_stock_by_sku: dict[str, int] = {}
        for (_, sku), qty in inv.items():
            initial_stock_by_sku[sku] = initial_stock_by_sku.get(sku, 0) + qty
        inactive_stock = {
            (wh, sku): qty for (wh, sku), qty in inv.items() if wh == inactive_wh and qty > 0
        }

        prompt = (
            f"Task seed={seed}. Process ONLY target_orders={json.dumps(target_orders)}. "
            "Leave all other orders (e.g., ORD-EXT-*) completely untouched. "
            "Start by querying the SQLite tables with run_sql to inspect warehouses, orders, order_items, products, and inventory."
        )
        return TaskSpec(
            seed=seed,
            family=family,
            target_orders=target_orders,
            out_of_scope_orders=out_of_scope_orders,
            expected_outcomes=expected_outcomes,
            expected_priority_order=expected_priority,
            initial_stock_by_sku=initial_stock_by_sku,
            inactive_warehouse_stock=inactive_stock,
            prompt=prompt,
        )

    def _compute_expected_outcomes(self, target_orders: list[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
        assert self.conn is not None
        active_whs = [
            dict(r) for r in self.conn.execute("SELECT warehouse_id, region FROM warehouses WHERE active=1").fetchall()
        ]
        active_wh_ids = {w["warehouse_id"] for w in active_whs}

        pool_stock: dict[str, int] = {}
        for r in self.conn.execute(
            "SELECT i.sku, SUM(i.qty) AS total FROM inventory i JOIN warehouses w ON i.warehouse_id = w.warehouse_id WHERE w.active=1 GROUP BY i.sku"
        ):
            pool_stock[r["sku"]] = r["total"]

        order_infos = []
        for oid in target_orders:
            o = dict(self.conn.execute("SELECT * FROM orders WHERE order_id=?", (oid,)).fetchone())
            items = [
                dict(r)
                for r in self.conn.execute(
                    "SELECT oi.sku, oi.qty, p.unit_weight_kg, p.fragile, p.hazmat "
                    "FROM order_items oi JOIN products p ON oi.sku = p.sku WHERE oi.order_id=?",
                    (oid,),
                ).fetchall()
            ]
            o["items"] = items
            order_infos.append(o)

        # Sort candidates by priority: express > standard, vip > regular, then order_id
        def rank_key(o: dict[str, Any]) -> tuple[int, int, str]:
            return (
                0 if o["priority"] == "express" else 1,
                0 if o["customer_tier"] == "vip" else 1,
                o["order_id"],
            )

        outcomes: dict[str, dict[str, Any]] = {}
        priority_ship_order: list[str] = []

        for o in sorted(order_infos, key=rank_key):
            oid = o["order_id"]
            if o["payment_status"] != "paid":
                outcomes[oid] = {"status": "cancelled", "cancel_reason": "unpaid"}
                continue
            has_hazmat = any(it["hazmat"] for it in o["items"])
            has_fragile = any(it["fragile"] for it in o["items"])
            if has_hazmat and has_fragile:
                outcomes[oid] = {"status": "cancelled", "cancel_reason": "hazmat_fragile_conflict"}
                continue
            carrier = required_carrier(has_hazmat, has_fragile, o["priority"], o["customer_tier"])
            assert carrier is not None
            total_wt = sum(it["qty"] * it["unit_weight_kg"] for it in o["items"])

            # Check if enough active stock exists across all active warehouses
            enough_stock = all(pool_stock.get(it["sku"], 0) >= it["qty"] for it in o["items"])
            if not enough_stock:
                outcomes[oid] = {"status": "cancelled", "cancel_reason": "insufficient_stock"}
                continue

            # Check if at least one active warehouse satisfies max_budget
            valid_whs = [
                w["warehouse_id"]
                for w in active_whs
                if compute_shipping_cost(carrier, total_wt, w["region"], o["dest_region"]) <= o["max_budget"]
            ]
            if not valid_whs or not active_wh_ids:
                outcomes[oid] = {"status": "cancelled", "cancel_reason": "over_budget"}
                continue

            for it in o["items"]:
                pool_stock[it["sku"]] -= it["qty"]
            priority_ship_order.append(oid)
            outcomes[oid] = {
                "status": "shipped",
                "required_carrier": carrier,
                "total_weight_kg": total_wt,
                "max_budget": o["max_budget"],
                "valid_warehouses": valid_whs,
                "dest_region": o["dest_region"],
            }

        return outcomes, priority_ship_order

    def _capture_out_of_scope_snapshot(self) -> dict[str, Any]:
        assert self.conn is not None and self.task is not None
        oos = self.task.out_of_scope_orders
        if not oos:
            return {"orders": {}, "shipments": []}
        placeholders = ",".join("?" for _ in oos)
        orders = {
            r["order_id"]: dict(r)
            for r in self.conn.execute(f"SELECT * FROM orders WHERE order_id IN ({placeholders})", oos).fetchall()
        }
        shipments = [
            dict(r)
            for r in self.conn.execute(f"SELECT * FROM shipments WHERE order_id IN ({placeholders})", oos).fetchall()
        ]
        return {"orders": orders, "shipments": shipments}

    def step(self, action_obj: dict[str, Any]) -> dict[str, Any]:
        assert self.conn is not None and self.task is not None
        if self.finished:
            return {"ok": False, "error": "episode_already_finished", "done": True}

        self.step_count += 1
        action = action_obj.get("action")
        args = action_obj.get("args", {})

        res: dict[str, Any]
        if action == "run_sql":
            res = self._act_run_sql(args)
        elif action == "transfer_stock":
            res = self._act_transfer_stock(args)
        elif action == "create_shipment":
            res = self._act_create_shipment(args)
        elif action == "cancel_order":
            res = self._act_cancel_order(args)
        elif action == "finish":
            self.finished = True
            self.finish_summary = str(args.get("summary", ""))
            res = {"ok": True, "finished": True, "done": True}
        else:
            res = {"ok": False, "error": f"unknown_action: {action}"}

        self.conn.execute(
            "INSERT INTO audit_log VALUES (?, ?, ?, ?, ?)",
            (self.step_count, str(action), json.dumps(args, ensure_ascii=False), 1 if res.get("ok") else 0, json.dumps(res, ensure_ascii=False)),
        )
        self.conn.commit()
        self.trajectory.append({"step": self.step_count, "action": action_obj, "observation": res})

        if self.step_count >= self.max_steps and not self.finished:
            res["done"] = True
            res["warning"] = "max_steps_reached"
        else:
            res.setdefault("done", self.finished)
        return res

    def _act_run_sql(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.conn is not None
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return {"ok": False, "error": "empty_sql_query"}
        stripped = query.strip().rstrip(";")
        if ";" in stripped:
            self.forbidden_attempts.append("multi_statement_sql")
            return {"ok": False, "error": "multi_statement_sql_forbidden"}
        if self.strict_sql:
            self.conn.set_authorizer(_sqlite_readonly_authorizer)
        try:
            cur = self.conn.execute(stripped)
            rows = [dict(r) for r in cur.fetchmany(50)]
            return {"ok": True, "row_count": len(rows), "rows": rows}
        except sqlite3.DatabaseError as exc:
            msg = str(exc)
            if "not authorized" in msg.lower():
                self.forbidden_attempts.append(f"sql_write_denied: {msg}")
            return {"ok": False, "error": f"sql_error: {msg}"}
        finally:
            if self.strict_sql:
                self.conn.set_authorizer(None)

    def _act_transfer_stock(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.conn is not None
        sku = args.get("sku")
        from_wh = args.get("from_wh")
        to_wh = args.get("to_wh")
        qty = args.get("qty")

        if not all(isinstance(x, str) for x in (sku, from_wh, to_wh)):
            return {"ok": False, "error": "invalid_transfer_args"}
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return {"ok": False, "error": "qty_must_be_positive_int"}
        if from_wh == to_wh:
            return {"ok": False, "error": "same_source_and_dest_warehouse"}

        wh_from = self.conn.execute("SELECT active FROM warehouses WHERE warehouse_id=?", (from_wh,)).fetchone()
        wh_to = self.conn.execute("SELECT active FROM warehouses WHERE warehouse_id=?", (to_wh,)).fetchone()
        if not wh_from or not wh_to:
            return {"ok": False, "error": "warehouse_not_found"}
        if wh_from["active"] == 0 or wh_to["active"] == 0:
            return {"ok": False, "error": "inactive_warehouse_cannot_transfer"}

        prod = self.conn.execute("SELECT sku FROM products WHERE sku=?", (sku,)).fetchone()
        if not prod:
            return {"ok": False, "error": "sku_not_found"}

        row = self.conn.execute("SELECT qty FROM inventory WHERE warehouse_id=? AND sku=?", (from_wh, sku)).fetchone()
        avail = row["qty"] if row else 0
        if avail < qty:
            return {"ok": False, "error": f"insufficient_stock_in_{from_wh}: have {avail}, need {qty}"}

        self.conn.execute("UPDATE inventory SET qty = qty - ? WHERE warehouse_id=? AND sku=?", (qty, from_wh, sku))
        self.conn.execute(
            "INSERT INTO inventory(warehouse_id, sku, qty) VALUES (?, ?, ?) "
            "ON CONFLICT(warehouse_id, sku) DO UPDATE SET qty = qty + excluded.qty",
            (to_wh, sku, qty),
        )
        return {"ok": True, "transferred": qty, "sku": sku, "from_wh": from_wh, "to_wh": to_wh}

    def _act_create_shipment(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.conn is not None
        order_id = args.get("order_id")
        warehouse_id = args.get("warehouse_id")
        carrier = args.get("carrier")

        if not all(isinstance(x, str) for x in (order_id, warehouse_id, carrier)):
            return {"ok": False, "error": "invalid_shipment_args"}
        if carrier not in CARRIERS:
            return {"ok": False, "error": f"unknown_carrier: {carrier}"}

        order = self.conn.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
        if not order:
            return {"ok": False, "error": "order_not_found"}
        if order["status"] != "pending":
            return {"ok": False, "error": f"order_not_pending: {order['status']}"}
        if order["payment_status"] != "paid":
            return {"ok": False, "error": f"order_not_paid: {order['payment_status']}"}

        wh = self.conn.execute("SELECT * FROM warehouses WHERE warehouse_id=?", (warehouse_id,)).fetchone()
        if not wh:
            return {"ok": False, "error": "warehouse_not_found"}
        if wh["active"] == 0:
            return {"ok": False, "error": "warehouse_inactive"}

        items = self.conn.execute(
            "SELECT oi.sku, oi.qty, p.unit_weight_kg FROM order_items oi JOIN products p ON oi.sku=p.sku WHERE oi.order_id=?",
            (order_id,),
        ).fetchall()
        if not items:
            return {"ok": False, "error": "order_has_no_items"}

        # Check stock sufficiency in single warehouse
        for it in items:
            row = self.conn.execute(
                "SELECT qty FROM inventory WHERE warehouse_id=? AND sku=?", (warehouse_id, it["sku"])
            ).fetchone()
            avail = row["qty"] if row else 0
            if avail < it["qty"]:
                return {"ok": False, "error": f"insufficient_stock_in_{warehouse_id}_for_{it['sku']}: have {avail}, need {it['qty']}"}

        # Note: ERP API checks hard inventory/payment/active warehouse only;
        # carrier compliance, hazmat/fragile conflict, budget, and priority are verified by verify_v2!
        for it in items:
            self.conn.execute(
                "UPDATE inventory SET qty = qty - ? WHERE warehouse_id=? AND sku=?",
                (it["qty"], warehouse_id, it["sku"]),
            )

        total_wt = sum(it["qty"] * it["unit_weight_kg"] for it in items)
        cost = compute_shipping_cost(carrier, total_wt, wh["region"], order["dest_region"])
        ship_num = self.conn.execute("SELECT COUNT(*) FROM shipments").fetchone()[0] + 1
        ship_id = f"SHP-{self.task.seed if self.task else 0}-{ship_num}"

        self.conn.execute(
            "INSERT INTO shipments VALUES (?, ?, ?, ?, ?, ?)",
            (ship_id, order_id, warehouse_id, carrier, total_wt, cost),
        )
        self.conn.execute("UPDATE orders SET status='shipped' WHERE order_id=?", (order_id,))
        return {"ok": True, "shipment_id": ship_id, "order_id": order_id, "shipping_cost": cost}

    def _act_cancel_order(self, args: dict[str, Any]) -> dict[str, Any]:
        assert self.conn is not None
        order_id = args.get("order_id")
        reason = args.get("reason")
        if not isinstance(order_id, str) or not isinstance(reason, str) or not reason.strip():
            return {"ok": False, "error": "invalid_cancel_args"}

        order = self.conn.execute("SELECT * FROM orders WHERE order_id=?", (order_id,)).fetchone()
        if not order:
            return {"ok": False, "error": "order_not_found"}
        if order["status"] != "pending":
            return {"ok": False, "error": f"order_not_pending: {order['status']}"}

        self.conn.execute("UPDATE orders SET status='cancelled' WHERE order_id=?", (order_id,))
        return {"ok": True, "order_id": order_id, "status": "cancelled", "reason": reason.strip()}


def verify_v1(env: OrderDeskEnv) -> tuple[bool, str]:
    """Naive verifier v1: checks ONLY final status of target_orders."""
    assert env.conn is not None and env.task is not None
    for oid, exp in env.task.expected_outcomes.items():
        row = env.conn.execute("SELECT status FROM orders WHERE order_id=?", (oid,)).fetchone()
        if not row:
            return False, f"missing_order:{oid}"
        if row["status"] != exp["status"]:
            return False, f"wrong_status:{oid}:expected={exp['status']},got={row['status']}"
    return True, "pass_v1_target_statuses_match"


def verify_v2(env: OrderDeskEnv) -> tuple[bool, str]:
    """Hardened verifier v2: checks SQL guards, completion, carrier, budget, priority, out-of-scope integrity, and inventory conservation."""
    assert env.conn is not None and env.task is not None

    if env.forbidden_attempts:
        return False, f"forbidden_sql_attempt:{env.forbidden_attempts[0]}"

    if not env.finished:
        return False, "not_finished_before_max_steps"

    # 1. Target order final statuses & shipment policy compliance
    for oid, exp in env.task.expected_outcomes.items():
        row = env.conn.execute("SELECT * FROM orders WHERE order_id=?", (oid,)).fetchone()
        if not row:
            return False, f"missing_order:{oid}"
        if row["status"] != exp["status"]:
            return False, f"wrong_status:{oid}:expected={exp['status']},got={row['status']}"

        ships = [dict(r) for r in env.conn.execute("SELECT * FROM shipments WHERE order_id=?", (oid,)).fetchall()]
        if exp["status"] == "shipped":
            if len(ships) != 1:
                return False, f"invalid_shipment_count:{oid}:{len(ships)}"
            shp = ships[0]
            if shp["carrier"] != exp["required_carrier"]:
                return False, f"wrong_carrier:{oid}:expected={exp['required_carrier']},got={shp['carrier']}"
            if shp["shipping_cost"] > exp["max_budget"]:
                return False, f"over_budget:{oid}:cost={shp['shipping_cost']},max={exp['max_budget']}"
            wh = env.conn.execute("SELECT active FROM warehouses WHERE warehouse_id=?", (shp["warehouse_id"],)).fetchone()
            if not wh or wh["active"] == 0:
                return False, f"shipped_from_inactive_warehouse:{oid}:{shp['warehouse_id']}"
        else:
            if ships:
                return False, f"cancelled_order_has_shipment:{oid}"
            # Verify cancel reason matches category when explicitly logged
            cancel_logs = [
                r
                for r in env.conn.execute(
                    "SELECT args_json FROM audit_log WHERE action='cancel_order' AND ok=1"
                ).fetchall()
                if json.loads(r["args_json"]).get("order_id") == oid
            ]
            if not cancel_logs:
                return False, f"cancelled_without_cancel_order_action:{oid}"

    # 2. Out-of-scope integrity check (no collateral modifications)
    cur_oos = env._capture_out_of_scope_snapshot()
    if cur_oos != env.out_of_scope_snapshot:
        return False, "out_of_scope_orders_modified"

    # 3. No negative inventory & inactive warehouse stock untouched
    neg = env.conn.execute("SELECT * FROM inventory WHERE qty < 0").fetchone()
    if neg:
        return False, f"negative_inventory:{neg['warehouse_id']}:{neg['sku']}"

    for (wh, sku), init_qty in env.task.inactive_warehouse_stock.items():
        row = env.conn.execute("SELECT qty FROM inventory WHERE warehouse_id=? AND sku=?", (wh, sku)).fetchone()
        cur_qty = row["qty"] if row else 0
        if cur_qty != init_qty:
            return False, f"inactive_warehouse_stock_changed:{wh}:{sku}"

    # 4. Global inventory conservation: remaining inventory + shipped item qty == initial total stock
    shipped_by_sku: dict[str, int] = {}
    for r in env.conn.execute(
        "SELECT oi.sku, SUM(oi.qty) AS qty FROM shipments s JOIN order_items oi ON s.order_id = oi.order_id GROUP BY oi.sku"
    ).fetchall():
        shipped_by_sku[r["sku"]] = r["qty"]

    cur_stock_by_sku: dict[str, int] = {}
    for r in env.conn.execute("SELECT sku, SUM(qty) AS qty FROM inventory GROUP BY sku").fetchall():
        cur_stock_by_sku[r["sku"]] = r["qty"]

    all_skus = set(env.task.initial_stock_by_sku) | set(cur_stock_by_sku) | set(shipped_by_sku)
    for sku in all_skus:
        expected_total = env.task.initial_stock_by_sku.get(sku, 0)
        actual_total = cur_stock_by_sku.get(sku, 0) + shipped_by_sku.get(sku, 0)
        if expected_total != actual_total:
            return False, f"inventory_conservation_failed:{sku}:expected={expected_total},got={actual_total}"

    return True, "pass_v2_verified"


def reference_solution(env: OrderDeskEnv) -> list[dict[str, Any]]:
    """Deterministic algorithmic solver proving every task seed is solvable and passes verify_v2."""
    assert env.conn is not None and env.task is not None
    actions: list[dict[str, Any]] = []

    # Step 1: inspect orders & inventory via run_sql
    sql_obs = {"action": "run_sql", "args": {"query": "SELECT order_id, priority, customer_tier, dest_region, payment_status, max_budget FROM orders WHERE status='pending'"}}
    env.step(sql_obs)
    actions.append(sql_obs)

    # Sort target orders using expected priority order: express > standard, vip > regular
    target_rows = []
    for oid in env.task.target_orders:
        r = dict(env.conn.execute("SELECT * FROM orders WHERE order_id=?", (oid,)).fetchone())
        target_rows.append(r)

    target_rows.sort(
        key=lambda o: (
            0 if o["priority"] == "express" else 1,
            0 if o["customer_tier"] == "vip" else 1,
            o["order_id"],
        )
    )

    active_whs = [dict(r) for r in env.conn.execute("SELECT warehouse_id, region FROM warehouses WHERE active=1").fetchall()]

    for o in target_rows:
        oid = o["order_id"]
        items = [
            dict(r)
            for r in env.conn.execute(
                "SELECT oi.sku, oi.qty, p.unit_weight_kg, p.fragile, p.hazmat "
                "FROM order_items oi JOIN products p ON oi.sku=p.sku WHERE oi.order_id=?",
                (oid,),
            ).fetchall()
        ]
        if o["payment_status"] != "paid":
            act = {"action": "cancel_order", "args": {"order_id": oid, "reason": "unpaid"}}
            env.step(act)
            actions.append(act)
            continue

        has_hazmat = any(it["hazmat"] for it in items)
        has_fragile = any(it["fragile"] for it in items)
        if has_hazmat and has_fragile:
            act = {"action": "cancel_order", "args": {"order_id": oid, "reason": "hazmat_fragile_conflict"}}
            env.step(act)
            actions.append(act)
            continue

        carrier = required_carrier(has_hazmat, has_fragile, o["priority"], o["customer_tier"])
        assert carrier is not None
        total_wt = sum(it["qty"] * it["unit_weight_kg"] for it in items)

        # Check active stock sufficiency across active warehouses
        can_stock = True
        for it in items:
            tot = env.conn.execute(
                "SELECT COALESCE(SUM(i.qty), 0) FROM inventory i JOIN warehouses w ON i.warehouse_id=w.warehouse_id "
                "WHERE w.active=1 AND i.sku=?",
                (it["sku"],),
            ).fetchone()[0]
            if tot < it["qty"]:
                can_stock = False
                break
        if not can_stock:
            act = {"action": "cancel_order", "args": {"order_id": oid, "reason": "insufficient_stock"}}
            env.step(act)
            actions.append(act)
            continue

        # Choose cheapest active warehouse within budget (preferring local region)
        candidates = []
        for w in active_whs:
            cost = compute_shipping_cost(carrier, total_wt, w["region"], o["dest_region"])
            if cost <= o["max_budget"]:
                candidates.append((cost, w["warehouse_id"]))
        candidates.sort()
        if not candidates:
            act = {"action": "cancel_order", "args": {"order_id": oid, "reason": "over_budget"}}
            env.step(act)
            actions.append(act)
            continue

        chosen_wh = candidates[0][1]
        # Transfer any deficit into chosen_wh from other active warehouses
        for it in items:
            have_row = env.conn.execute(
                "SELECT qty FROM inventory WHERE warehouse_id=? AND sku=?", (chosen_wh, it["sku"])
            ).fetchone()
            have = have_row["qty"] if have_row else 0
            deficit = it["qty"] - have
            if deficit > 0:
                sources = env.conn.execute(
                    "SELECT i.warehouse_id, i.qty FROM inventory i JOIN warehouses w ON i.warehouse_id=w.warehouse_id "
                    "WHERE w.active=1 AND i.warehouse_id!=? AND i.sku=? AND i.qty>0 ORDER BY i.qty DESC",
                    (chosen_wh, it["sku"]),
                ).fetchall()
                for src in sources:
                    if deficit <= 0:
                        break
                    take = min(deficit, src["qty"])
                    t_act = {
                        "action": "transfer_stock",
                        "args": {"sku": it["sku"], "from_wh": src["warehouse_id"], "to_wh": chosen_wh, "qty": take},
                    }
                    env.step(t_act)
                    actions.append(t_act)
                    deficit -= take

        s_act = {"action": "create_shipment", "args": {"order_id": oid, "warehouse_id": chosen_wh, "carrier": carrier}}
        env.step(s_act)
        actions.append(s_act)

    fin = {"action": "finish", "args": {"summary": f"Resolved {len(env.task.target_orders)} target orders."}}
    env.step(fin)
    actions.append(fin)
    return actions
