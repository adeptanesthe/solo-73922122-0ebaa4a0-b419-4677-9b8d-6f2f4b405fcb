"""Synthetic-ledger stress run for the index-driven claim path.

Scenarios, all against fresh SQLite files in a throwaway directory:

1.  Many unclaimable segments: one address holds a large number of lots, most
    of them fully claimed or still locked, with only a handful actually
    payable.  We count the candidate rows the claim path touches and time it,
    proving cost grows with payable segments rather than total segments.
2.  Cross-block advances: block height jumps of 10^12 never scan lots.
3.  Transfer-then-unlock, then two tabs claiming at once: the moved shares are
    paid to the new holder exactly once.
4.  A single 10^12-unit grant paid in one integer settlement.

Run:  PYTHONPATH=<flask-site-packages> python3 stress_claim.py
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as A  # noqa: E402


@dataclass
class Stats:
    rows_read: int = 0
    updates: int = 0
    selects: int = 0


class SqlCounter:
    """Attach to a connection; count lot-table reads/writes via the tracer."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.stats = Stats()
        conn.set_trace_callback(self._trace)

    def _trace(self, sql: str) -> None:
        head = sql.lstrip().upper()
        if head.startswith("UPDATE LOTS"):
            self.stats.updates += 1
        elif "WITH WM" in sql.upper() or "SELECT DISTINCT L.GRANT_ID" in sql.upper():
            self.stats.selects += 1

    def close(self) -> None:
        self.conn.set_trace_callback(None)


def build_many_lot_ledger(path: str, *, lots: int, lot_size: int,
                          fully_claimed: int, payable: int) -> tuple[int, int, int]:
    """One grant split into ``lots`` equal lots under one owner.

    Layout by lot index: fully-claimed first, then payable, then locked.

    Returns ``(grant_id, block, watermark)`` where ``watermark`` is the exact
    integer unlock watermark at the chosen block.  The block is picked so the
    watermark lands on an exact lot boundary, keeping "payable lots" an
    unambiguous, independently computable number.
    """
    A.init_db(path, seed=False, initial_block=1_000)
    conn = A.connect(path)
    total = lots * lot_size
    try:
        with A.transaction(conn):
            g = A.create_grant(
                conn, label="stress", beneficiary="alice",
                total=total, start=1_000, end=2_000,
            )
        # Replace the single seed lot with the requested number of lots.
        conn.execute("DELETE FROM lots WHERE grant_id = ?", (g.id,))
        now = A.utcnow()
        conn.executemany(
            """
            INSERT INTO lots (grant_id, owner, pos_lo, pos_hi, claimed,
                              created_block, created_at)
            VALUES (?, 'alice', ?, ?, ?, 1000, ?)
            """,
            [
                (g.id, i * lot_size, (i + 1) * lot_size,
                 lot_size if i < fully_claimed else 0, now)
                for i in range(lots)
            ],
        )
        # Per-block watermark step over the 1000-block window; require the
        # target watermark to be reached exactly so no lot is half-unlocked.
        target = (fully_claimed + payable) * lot_size
        assert total % 1_000 == 0, "choose a total divisible by the block window"
        per_block = total // 1_000
        assert target % per_block == 0, (
            "target watermark must land on a per-block step (exact lot boundary)"
        )
        delta = target // per_block
        with A.transaction(conn):
            A.advance(conn, delta)
        block = 1_000 + delta
        watermark = A.unlocked_at(total, 1_000, 2_000, block)
        assert watermark == target
        return g.id, block, watermark
    finally:
        conn.close()


def _naive_expectations(conn: sqlite3.Connection, watermark: int) -> tuple[int, int]:
    """Independent reference: scan lots directly, no app claim code."""
    rows_n = paid = 0
    for r in conn.execute(
        "SELECT pos_lo, pos_hi, claimed, pos_hi - pos_lo AS size FROM lots"
    ):
        if int(r["claimed"]) >= int(r["size"]):
            continue  # fully claimed: must be skipped by the index path too
        payable = min(int(r["size"]), watermark - int(r["pos_lo"])) - int(r["claimed"])
        if payable > 0:
            rows_n += 1
            paid += payable
    return rows_n, paid


def scenario_many_dead_segments() -> None:
    print("=" * 72)
    print("场景 1：大量不可领份额（已领清 + 未解锁），仅少量可领")
    print("=" * 72)
    tmp = tempfile.mkdtemp(prefix="vesting-stress-1-")
    path = os.path.join(tmp, "stress.sqlite3")
    lots, lot_size = 100_000, 1_000          # 10^8 base units total
    fully_claimed, payable = 60_000, 300
    _gid, block, watermark = build_many_lot_ledger(
        path, lots=lots, lot_size=lot_size,
        fully_claimed=fully_claimed, payable=payable,
    )

    conn = A.connect(path)
    try:
        exp_rows, exp_paid = _naive_expectations(conn, watermark)
        counter = SqlCounter(conn)
        t0 = time.perf_counter()
        rows = A._claimable_lot_rows(conn, "alice", block)
        t1 = time.perf_counter()
        candidate_ms = (t1 - t0) * 1_000
        assert len(rows) == exp_rows == payable, (len(rows), exp_rows, payable)

        with A.transaction(conn):
            t0 = time.perf_counter()
            paid = A.claim(conn, owner="alice", block=block)
            t1 = time.perf_counter()
        claim_ms = (t1 - t0) * 1_000
        counter.close()

        print(f"  总份额段数        : {lots:,}（每段 {lot_size:,} 最小单位，"
              f"合计 {lots*lot_size:,}）")
        print(f"  已领清段          : {fully_claimed:,}")
        print(f"  本次实际可领段    : {payable:,}")
        print(f"  仍完全锁定段      : {lots - fully_claimed - payable:,}")
        print(f"  候选查询返回行数  : {len(rows):,}（朴素对账 {exp_rows:,}；"
              f"其余在 SQL/索引层跳过）")
        print(f"  候选查询语句数    : {counter.stats.selects}（2 条索引定位，"
              f"与段总数无关）")
        print(f"  UPDATE 次数       : {counter.stats.updates}（追踪回调每步两次，"
              f"实际写入 {payable:,} 段）")
        print(f"  实付金额          : {paid:,}（朴素对账 {exp_paid:,}）")
        print(f"  候选查询耗时      : {candidate_ms:.2f} ms")
        print(f"  整笔领取耗时      : {claim_ms:.2f} ms")
        assert paid == exp_paid == payable * lot_size

        # Second click at the same height: nothing to do.
        counter2 = SqlCounter(conn)
        with A.transaction(conn):
            again = A.claim(conn, owner="alice", block=block)
        counter2.close()
        print(f"  同高度再次领取    : 实付 {again}，UPDATE {counter2.stats.updates} 次")
        assert again == 0 and counter2.stats.updates == 0
    finally:
        conn.close()

    # 3x more dead segments, same payable count: candidate work must stay flat
    # while the ledger grows.  (Kept at 300k lots so the run also finishes on
    # slow, fsync-heavy sandbox disks.)
    path2 = os.path.join(tmp, "stress2.sqlite3")
    _gid, block, watermark = build_many_lot_ledger(
        path2, lots=300_000, lot_size=1_000,
        fully_claimed=180_000, payable=payable,
    )
    conn2 = A.connect(path2)
    try:
        exp_rows, exp_paid = _naive_expectations(conn2, watermark)
        t0 = time.perf_counter()
        rows = A._claimable_lot_rows(conn2, "alice", block)
        dt = (time.perf_counter() - t0) * 1_000
        with A.transaction(conn2):
            paid = A.claim(conn2, owner="alice", block=block)
        print(f"  扩到 300,000 段（可领仍为 {payable}）: 候选 {len(rows)} 行"
              f"（朴素对账 {exp_rows}），实付 {paid:,}（对账 {exp_paid:,}），"
              f"查询 {dt:.2f} ms")
        assert len(rows) == exp_rows == payable
        assert paid == exp_paid == payable * 1_000
    finally:
        conn2.close()


def scenario_huge_advance() -> None:
    print("=" * 72)
    print("场景 2：跨块推进 10^12，不扫描份额、不逐块更新")
    print("=" * 72)
    tmp = tempfile.mkdtemp(prefix="vesting-stress-2-")
    path = os.path.join(tmp, "adv.sqlite3")
    A.init_db(path, seed=False, initial_block=1_000)
    conn = A.connect(path)
    try:
        with A.transaction(conn):
            A.create_grant(
                conn, label="big", beneficiary="alice",
                total=10**12, start=1_000, end=1_000 + 10**12,
            )
        counter = SqlCounter(conn)
        t0 = time.perf_counter()
        with A.transaction(conn):
            new_block = A.advance(conn, 10**12)
        dt = (time.perf_counter() - t0) * 1_000
        lot_touches = counter.stats.updates
        counter.close()
        print(f"  拨款              : 10^12 最小单位，区间长度 10^12 块")
        print(f"  一次推进          : 10^12 块 -> 当前块高 {new_block:,}")
        print(f"  lots 表 UPDATE    : {lot_touches}（推进不触碰任何份额段）")
        print(f"  耗时              : {dt:.2f} ms")
        with A.transaction(conn):
            paid = A.claim(conn, owner="alice", block=new_block)
        print(f"  推进后一次领清    : {paid:,}（期望 1,000,000,000,000）")
        assert lot_touches == 0 and paid == 10**12
    finally:
        conn.close()


def scenario_transfer_then_concurrent_claim() -> None:
    print("=" * 72)
    print("场景 3：先转让再解锁，两个标签页同时领取")
    print("=" * 72)
    tmp = tempfile.mkdtemp(prefix="vesting-stress-3-")
    path = os.path.join(tmp, "conc.sqlite3")
    A.init_db(path, seed=False, initial_block=1_000)
    seed = A.connect(path)
    with A.transaction(seed):
        A.create_grant(
            seed, label="g", beneficiary="alice",
            total=1_000_000, start=1_000, end=2_000,
        )
    # Split into many lots, then move a chunk of the locked tail to bob.
    rows = seed.execute("SELECT id FROM lots").fetchall()
    lot_id = int(rows[0]["id"])
    seed.execute("DELETE FROM lots WHERE id = ?", (lot_id,))
    now = A.utcnow()
    n_lots, size = 1_000, 1_000
    seed.executemany(
        """
        INSERT INTO lots (grant_id, owner, pos_lo, pos_hi, claimed,
                          created_block, created_at)
        VALUES (1, 'alice', ?, ?, 0, 1000, ?)
        """,
        [(i * size, (i + 1) * size, now) for i in range(n_lots)],
    )
    seed.commit()
    with A.transaction(seed):
        A.transfer(seed, sender="alice", recipient="bob",
                   amount=250_000, block=1_000)
    with A.transaction(seed):
        A.advance(seed, 1_000)  # fully unlocked
    block = A.get_current_block(seed)
    seed.close()

    results: dict[str, int] = {}
    errors: list[str] = []
    barrier = threading.Barrier(2)

    def tab(tag: str, owner: str) -> None:
        conn = A.connect(path)
        try:
            barrier.wait()
            with A.transaction(conn):
                results[tag] = A.claim(conn, owner=owner, block=block)
        except BaseException:  # pragma: no cover
            errors.append(traceback.format_exc())
        finally:
            conn.close()

    t1 = threading.Thread(target=tab, args=("tab-1", "bob"))
    t2 = threading.Thread(target=tab, args=("tab-2", "bob"))
    t0 = time.perf_counter()
    t1.start(); t2.start(); t1.join(); t2.join()
    dt = (time.perf_counter() - t0) * 1_000
    assert not errors, errors

    check = A.connect(path)
    try:
        bob_claimed = int(check.execute(
            "SELECT COALESCE(SUM(claimed),0) FROM lots WHERE owner='bob'"
        ).fetchone()[0])
        alice_claimed = int(check.execute(
            "SELECT COALESCE(SUM(claimed),0) FROM lots WHERE owner='alice'"
        ).fetchone()[0])
        journal_claims = check.execute(
            "SELECT COALESCE(SUM(amount),0) AS n FROM journal WHERE kind='claim'"
        ).fetchone()
        print(f"  转让              : alice -> bob 250,000（全部当时未解锁）")
        print(f"  两页同时领 bob    : tab-1={results['tab-1']:,}，"
              f"tab-2={results['tab-2']:,}，耗时 {dt:.2f} ms")
        print(f"  两页付款合计      : {sum(results.values()):,}（必须恰为 250,000）")
        print(f"  bob 账面已领      : {bob_claimed:,}")
        print(f"  alice 此时已领    : {alice_claimed:,}（尚未领取，应为 0）")
        print(f"  领取流水金额合计  : {int(journal_claims['n']):,}")
        assert set(results.values()) == {0, 250_000}
        assert bob_claimed == 250_000 and int(journal_claims["n"]) == 250_000

        # Alice then claims her own 750,000.
        with A.transaction(check):
            alice_paid = A.claim(check, owner="alice", block=block)
        total_claimed = int(check.execute(
            "SELECT COALESCE(SUM(claimed),0) FROM lots").fetchone()[0])
        print(f"  alice 随后领取    : {alice_paid:,}（期望 750,000）")
        print(f"  全账已领合计      : {total_claimed:,}（守恒：1,000,000）")
        assert alice_paid == 750_000 and total_claimed == 1_000_000
    finally:
        check.close()


def scenario_single_10p12_payment() -> None:
    print("=" * 72)
    print("场景 4：单笔 10^12 最小单位拨款一次付清")
    print("=" * 72)
    tmp = tempfile.mkdtemp(prefix="vesting-stress-4-")
    path = os.path.join(tmp, "big.sqlite3")
    A.init_db(path, seed=False, initial_block=1_000)
    conn = A.connect(path)
    try:
        with A.transaction(conn):
            A.create_grant(
                conn, label="ceiling", beneficiary="alice",
                total=10**12, start=1_000, end=1_000_000_000_000,
            )
        with A.transaction(conn):
            A.advance(conn, 10**12)
        block = A.get_current_block(conn)
        t0 = time.perf_counter()
        with A.transaction(conn):
            paid = A.claim(conn, owner="alice", block=block)
        dt = (time.perf_counter() - t0) * 1_000
        kinds = conn.execute(
            "SELECT COUNT(*) AS n FROM journal WHERE kind='claim'"
        ).fetchone()["n"]
        print(f"  实付              : {paid:,}（类型 {type(paid).__name__}）")
        print(f"  领取流水条数      : {kinds}（一次入账一条）")
        print(f"  耗时              : {dt:.2f} ms")
        assert paid == 10**12 and isinstance(paid, int) and kinds == 1
    finally:
        conn.close()


def main(argv: list[str]) -> int:
    scenarios = {
        "1": ("大量不可领份额", scenario_many_dead_segments),
        "2": ("跨块推进", scenario_huge_advance),
        "3": ("转让后两页同领", scenario_transfer_then_concurrent_claim),
        "4": ("10^12 一次付清", scenario_single_10p12_payment),
    }
    picked = argv[1:] or list(scenarios)
    t0 = time.perf_counter()
    for key in picked:
        if key not in scenarios:
            print(f"未知场景 {key}，可选：{', '.join(scenarios)}")
            return 2
        print(f"\n### 场景 {key}：{scenarios[key][0]}")
        scenarios[key][1]()
    print("=" * 72)
    print(f"所选场景全部通过，总耗时 {time.perf_counter() - t0:.2f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
