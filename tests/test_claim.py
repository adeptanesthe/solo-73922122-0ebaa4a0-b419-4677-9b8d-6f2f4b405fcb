"""Tests for the index-driven claim path and its operational guarantees.

Covers the requirements added on top of the original drill:

* clicking "claim" locates the owner's segments through an index; fully
  claimed segments and segments with no unlocked amount are skipped inside
  the database engine, so Python work grows only with segments actually paid;
* one-shot payment of everything unlocked-but-unclaimed, integer only,
  including a single 10^12-unit grant;
* shares transferred before they unlock are claimed by their new holder;
* two tabs claiming the same shares at once pay them exactly once;
* a ledger written by the previous schema opens unchanged (indexes are added
  in place), past claims and journal entries survive, and everything still
  unclaimed can be claimed after the upgrade and again after a restart.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as A  # noqa: E402


class ClaimBase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "claim.sqlite3")
        A.init_db(self.path, seed=False, initial_block=1_000)
        self.conn = A.connect(self.path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def tx(self):
        return A.transaction(self.conn)

    def block(self) -> int:
        return A.get_current_block(self.conn)

    def split_into_lots(self, grant_id: int, count: int, owners: list[str] | None = None) -> list[int]:
        """Replace a grant's single seed lot with ``count`` equal-sized lots."""
        row = self.conn.execute(
            "SELECT total FROM grants WHERE id = ?", (grant_id,)
        ).fetchone()
        total = int(row["total"])
        if total % count:
            raise ValueError("choose a count that divides the grant total")
        step = total // count
        self.conn.execute("DELETE FROM lots WHERE grant_id = ?", (grant_id,))
        ids = []
        now = A.utcnow()
        for i in range(count):
            owner = owners[i % len(owners)] if owners else "alice"
            cur = self.conn.execute(
                """
                INSERT INTO lots (grant_id, owner, pos_lo, pos_hi, claimed,
                                  created_block, created_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (grant_id, owner, i * step, (i + 1) * step, self.block(), now),
            )
            ids.append(int(cur.lastrowid))
        return ids

    def mark_fully_claimed(self, lot_ids: list[int]) -> None:
        now = A.utcnow()
        for lot_id in lot_ids:
            r = self.conn.execute(
                "SELECT grant_id, pos_lo, pos_hi FROM lots WHERE id = ?", (lot_id,)
            ).fetchone()
            size = int(r["pos_hi"]) - int(r["pos_lo"])
            self.conn.execute(
                "UPDATE lots SET claimed = pos_hi - pos_lo WHERE id = ?", (lot_id,)
            )
            self.conn.execute(
                """
                INSERT INTO journal
                    (at, block, kind, grant_id, from_addr, to_addr, amount,
                     start_block, end_block, pos_lo, pos_hi, note)
                VALUES (?, ?, 'claim', ?, NULL, 'alice', ?, NULL, NULL, ?, ?, ?)
                """,
                (now, self.block(), int(r["grant_id"]), size,
                 int(r["pos_lo"]), int(r["pos_hi"]), f"lot #{lot_id}"),
            )

    def claimed_total(self, address: str) -> int:
        return int(
            self.conn.execute(
                "SELECT COALESCE(SUM(claimed), 0) AS n FROM lots WHERE owner = ?",
                (address,),
            ).fetchone()["n"]
        )


class TestClaimSkipsDeadSegments(ClaimBase):
    def _lot_statements(self, conn: sqlite3.Connection) -> list[str]:
        seen = []

        def record(sql: str) -> None:
            head = sql.lstrip().upper()
            if head.startswith("UPDATE LOTS") or "WITH WM" in sql.upper():
                seen.append(sql)

        conn.set_trace_callback(record)
        return seen

    def test_only_payable_segments_reach_python(self):
        with self.tx():
            g = A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=300_000, start=1_000, end=2_000,
            )
        # 300 lots of 1,000, in three unambiguous bands:
        #   lots 0..99   positions [0, 100_000)     -> fully claimed
        #   lots 100..199 positions [100_000, 200_000) -> payable at watermark
        #   lots 200..299 positions [200_000, 300_000) -> still fully locked
        ids = self.split_into_lots(g.id, 300)
        with self.tx():
            self.mark_fully_claimed(ids[:100])
        with self.tx():
            A.advance(self.conn, 500)                  # block 1500 -> watermark 150,000
        self.assertEqual(self.block(), 1_500)

        rows = A._claimable_lot_rows(self.conn, "alice", self.block())
        # Watermark 150,000: lots 100..148 are fully below it (49 lots), lot 149
        # straddles it and pays its first 500, lots 150..299 stay locked.
        self.assertEqual(len(rows), 50)
        self.assertEqual(
            sorted(int(r["lot_id"]) for r in rows), sorted(ids[100:150])
        )

        seen = self._lot_statements(self.conn)
        with self.tx():
            paid = A.claim(self.conn, owner="alice", block=self.block())
        self.conn.set_trace_callback(None)

        # The SQLite trace callback fires twice per UPDATE (prepare + first
        # step), so count distinct lot ids rather than callback invocations.
        updated_ids = {
            int(part.split("WHERE id =")[1].strip())
            for s in seen
            if s.lstrip().upper().startswith("UPDATE LOTS")
            for part in (s,)
            if "WHERE id =" in s
        }
        self.assertEqual(len(updated_ids), 50)
        self.assertEqual(updated_ids, set(ids[100:150]))

        # Re-claiming at the same height performs no update at all.
        seen2 = self._lot_statements(self.conn)
        with self.tx():
            again = A.claim(self.conn, owner="alice", block=self.block())
        self.conn.set_trace_callback(None)
        self.assertEqual(again, 0)
        self.assertFalse(
            any(s.lstrip().upper().startswith("UPDATE LOTS") for s in seen2)
        )

    def test_claimable_rows_match_naive_formula(self):
        with self.tx():
            g = A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=10_000, start=1_000, end=2_000,
            )
        ids = self.split_into_lots(g.id, 40)  # 250 per lot
        with self.tx():
            A.advance(self.conn, 333)        # block 1333 -> watermark 3330
        rows = A._claimable_lot_rows(self.conn, "alice", self.block())
        naive = 0
        for lot, claimed in A.list_lots(self.conn, owner="alice"):
            naive += max(0, lot.unlocked(self.block()) - claimed)
        via_rows = sum(
            min(int(r["pos_hi"]) - int(r["pos_lo"]),
                int(r["watermark"]) - int(r["pos_lo"])) - int(r["claimed"])
            for r in rows
        )
        self.assertEqual(via_rows, naive)
        # Only the 13 lots fully below position 3330 plus the one straddling
        # it are returned; the other 26 are skipped in SQL.
        self.assertEqual(len(rows), 14)


class TestOneShotAndIntegers(ClaimBase):
    def test_full_10p12_grant_single_payment(self):
        with self.tx():
            A.create_grant(
                self.conn, label="big", beneficiary="alice",
                total=10**12, start=1_000, end=1_000_000_000_000,
            )
        with self.tx():
            A.advance(self.conn, 10**12)
        rows = A._claimable_lot_rows(self.conn, "alice", self.block())
        self.assertEqual(len(rows), 1)
        with self.tx():
            paid = A.claim(self.conn, owner="alice", block=self.block())
        self.assertEqual(paid, 10**12)
        self.assertIsInstance(paid, int)
        claim_journal = self.conn.execute(
            "SELECT amount FROM journal WHERE kind = 'claim'"
        ).fetchall()
        self.assertEqual([int(r["amount"]) for r in claim_journal], [10**12])

    def test_huge_schedule_keeps_exact_integer_watermark(self):
        # The intermediate product total*(block-start) reaches ~10^24 here,
        # past int64 (about 9.2e18): SQLite alone would silently switch the
        # watermark arithmetic to REAL; the claim path must keep it in Python
        # integers and land on the exact floor value.
        total = 10**12
        start, end = 0, 10**12
        with self.tx():
            A.create_grant(
                self.conn, label="huge", beneficiary="alice",
                total=total, start=start, end=end,
            )
        with self.tx():
            A.advance(self.conn, 10**11)
        block = self.block()
        first_watermark = total * (block - start) // (end - start)
        rows = A._claimable_lot_rows(self.conn, "alice", block)
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0]["watermark"]), first_watermark)
        with self.tx():
            paid = A.claim(self.conn, owner="alice", block=block)
        self.assertEqual(paid, first_watermark)
        # No float artefacts: the stored journal amount is the exact integer.
        stored = int(
            self.conn.execute(
                "SELECT amount FROM journal WHERE kind='claim'"
            ).fetchone()["amount"]
        )
        self.assertEqual(stored, first_watermark)
        self.assertEqual(type(stored), int)
        # And a second, non-round height where the floor bites: the product
        # total*(block-start) ~= 3.3e23 still overflows int64.
        with self.tx():
            A.advance(self.conn, 233_333_333_333)
        block = self.block()
        second_watermark = total * (block - start) // (end - start)
        with self.tx():
            paid = A.claim(self.conn, owner="alice", block=block)
        # Incremental payment = new watermark minus what was paid earlier.
        self.assertEqual(paid, second_watermark - first_watermark)
        stored = int(
            self.conn.execute(
                "SELECT amount FROM journal ORDER BY id DESC LIMIT 1"
            ).fetchone()["amount"]
        )
        self.assertEqual(type(stored), int)
        self.assertEqual(stored, second_watermark - first_watermark)

    def test_partial_claims_remain_consistent_across_heights(self):
        with self.tx():
            A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=1_000, start=1_000, end=2_000,
            )
        with self.tx():
            A.advance(self.conn, 100)
        with self.tx():
            first = A.claim(self.conn, owner="alice", block=self.block())
        self.assertEqual(first, 100)
        with self.tx():
            A.advance(self.conn, 100)
        with self.tx():
            second = A.claim(self.conn, owner="alice", block=self.block())
        self.assertEqual(second, 100)
        with self.tx():
            A.advance(self.conn, 800)
        with self.tx():
            tail = A.claim(self.conn, owner="alice", block=self.block())
        self.assertEqual(tail, 800)
        self.assertEqual(self.claimed_total("alice"), 1_000)


class TestTransferredShares(ClaimBase):
    def test_transfer_then_unlock_goes_to_new_holder(self):
        with self.tx():
            A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=1_000, start=1_000, end=2_000,
            )
        # Everything still locked: move 300 latest-unlocking shares to bob.
        with self.tx():
            A.transfer(
                self.conn, sender="alice", recipient="bob",
                amount=300, block=self.block(),
            )
        with self.tx():
            A.advance(self.conn, 1_000)  # fully unlocked at block 2000
        with self.tx():
            bob_paid = A.claim(self.conn, owner="bob", block=self.block())
            alice_paid = A.claim(self.conn, owner="alice", block=self.block())
        self.assertEqual(bob_paid, 300)
        self.assertEqual(alice_paid, 700)
        # Neither can be paid twice.
        with self.tx():
            self.assertEqual(A.claim(self.conn, owner="bob", block=self.block()), 0)
            self.assertEqual(A.claim(self.conn, owner="alice", block=self.block()), 0)
        self.assertEqual(self.claimed_total("bob"), 300)
        self.assertEqual(self.claimed_total("alice"), 700)

    def test_claim_skips_sender_after_full_lot_moves(self):
        with self.tx():
            g = A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=10_000, start=1_000, end=2_000,
            )
        ids = self.split_into_lots(g.id, 10)  # 1000 per lot, all locked
        with self.tx():
            A.transfer(
                self.conn, sender="alice", recipient="bob",
                amount=4_000, block=self.block(),
            )
        # The four transferred lots were deleted from alice and recreated under
        # bob: alice's candidate read must not touch them.
        rows = A._claimable_lot_rows(self.conn, "alice", self.block())
        self.assertEqual(rows, [])
        with self.tx():
            A.advance(self.conn, 1_000)
        with self.tx():
            self.assertEqual(A.claim(self.conn, owner="bob", block=self.block()), 4_000)
            self.assertEqual(A.claim(self.conn, owner="alice", block=self.block()), 6_000)


class TestConcurrentClaims(ClaimBase):
    def test_two_workers_claim_same_shares_once(self):
        with self.tx():
            A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=10_000, start=1_000, end=2_000,
            )
        ids = self.split_into_lots(self.conn.execute(
            "SELECT id FROM grants ORDER BY id DESC LIMIT 1").fetchone()["id"], 20)
        with self.tx():
            A.advance(self.conn, 600)  # block 1600 -> watermark 6000, 12 lots payable
        block = self.block()
        # No open transaction may linger on this connection, or the workers
        # below could never acquire the SQLite write lock.
        self.assertFalse(self.conn.in_transaction)

        # Two separate connections, like two browser tabs against one server.
        # Each worker opens its own connection (Python's sqlite3 forbids
        # sharing one connection object across threads).
        results: dict[str, int] = {}
        barrier = threading.Barrier(2)

        def worker(tag: str) -> None:
            barrier.wait()
            conn = A.connect(self.path)
            try:
                with A.transaction(conn):
                    results[tag] = A.claim(conn, owner="alice", block=block)
            finally:
                conn.close()

        t1 = threading.Thread(target=worker, args=("t1",))
        t2 = threading.Thread(target=worker, args=("t2",))
        t1.start(); t2.start(); t1.join(); t2.join()

        self.assertEqual(results["t1"] + results["t2"], 6_000)
        self.assertEqual(set(results.values()), {0, 6_000})
        self.assertEqual(self.claimed_total("alice"), 6_000)
        paid_entries = self.conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS n FROM journal WHERE kind='claim'"
        ).fetchone()
        self.assertEqual(int(paid_entries["n"]), 6_000)

    def test_many_concurrent_claims_pay_exactly_once(self):
        with self.tx():
            A.create_grant(
                self.conn, label="g", beneficiary="alice",
                total=100_000, start=1_000, end=2_000,
            )
        with self.tx():
            A.advance(self.conn, 1_000)  # fully unlocked
        block = self.block()
        self.assertFalse(self.conn.in_transaction)
        totals: list[int] = []
        errors: list[BaseException] = []
        lock = threading.Lock()
        start = threading.Event()

        def worker() -> None:
            start.wait()
            conn = A.connect(self.path)
            try:
                with A.transaction(conn):
                    n = A.claim(conn, owner="alice", block=block)
                with lock:
                    totals.append(n)
            except BaseException as exc:  # pragma: no cover - failure path
                with lock:
                    errors.append(exc)
            finally:
                conn.close()

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads: t.start()
        start.set()
        for t in threads: t.join()
        self.assertEqual(errors, [])
        self.assertEqual(sum(totals), 100_000)
        self.assertEqual(sorted(totals, reverse=True)[0], 100_000)
        self.assertEqual(sum(1 for n in totals if n > 0), 1)


class TestUpgradeAndRestart(ClaimBase):
    def _build_legacy_schema(self, path: str) -> None:
        """Create a database with the pre-upgrade schema (no new indexes)."""
        conn = sqlite3.connect(path)
        try:
            conn.executescript(
                """
                CREATE TABLE settings (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_block INTEGER NOT NULL CHECK (current_block >= 0)
                );
                CREATE TABLE grants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL DEFAULT '',
                    beneficiary TEXT NOT NULL,
                    total INTEGER NOT NULL CHECK (total > 0),
                    start_block INTEGER NOT NULL CHECK (start_block >= 0),
                    end_block INTEGER NOT NULL CHECK (end_block > start_block),
                    created_at TEXT NOT NULL
                );
                CREATE TABLE lots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    grant_id INTEGER NOT NULL REFERENCES grants(id),
                    owner TEXT NOT NULL,
                    pos_lo INTEGER NOT NULL CHECK (pos_lo >= 0),
                    pos_hi INTEGER NOT NULL CHECK (pos_hi > 0),
                    claimed INTEGER NOT NULL DEFAULT 0 CHECK (claimed >= 0),
                    created_block INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX idx_lots_owner ON lots(owner);
                CREATE INDEX idx_lots_grant ON lots(grant_id);
                CREATE TABLE journal (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    at TEXT NOT NULL,
                    block INTEGER NOT NULL,
                    kind TEXT NOT NULL CHECK (kind IN ('grant','advance','transfer','claim')),
                    grant_id INTEGER, from_addr TEXT, to_addr TEXT,
                    amount INTEGER NOT NULL,
                    start_block INTEGER, end_block INTEGER,
                    pos_lo INTEGER, pos_hi INTEGER,
                    note TEXT NOT NULL DEFAULT ''
                );
                """
            )
            now = A.utcnow()
            conn.execute("INSERT INTO settings (id, current_block) VALUES (1, 1000)")
            cur = conn.execute(
                "INSERT INTO grants (label,beneficiary,total,start_block,end_block,created_at)"
                " VALUES ('legacy','alice',1000,1000,2000,?)", (now,))
            gid = cur.lastrowid
            conn.execute(
                "INSERT INTO lots (grant_id,owner,pos_lo,pos_hi,claimed,created_block,created_at)"
                " VALUES (?, 'alice', 0, 1000, 250, 1000, ?)", (gid, now))
            conn.execute(
                "INSERT INTO journal (at,block,kind,grant_id,to_addr,amount,note)"
                " VALUES (?,1000,'claim',?,'alice',250,'legacy claim')", (now, gid))
            conn.commit()
        finally:
            conn.close()

    def test_legacy_ledger_upgrades_and_keeps_history(self):
        legacy = os.path.join(self.tmp.name, "legacy.sqlite3")
        self._build_legacy_schema(legacy)

        # Opening via the current connect() runs the idempotent schema script.
        upgraded = A.connect(legacy)
        try:
            names = {
                r["name"]
                for r in upgraded.execute("PRAGMA index_list('lots')").fetchall()
            }
            self.assertIn("idx_lots_owner_grant", names)
            self.assertIn("idx_lots_open", names)

            # Historical claim amount and journal row are untouched.
            claimed = int(upgraded.execute(
                "SELECT claimed FROM lots WHERE owner='alice'").fetchone()[0])
            self.assertEqual(claimed, 250)
            note = upgraded.execute(
                "SELECT note FROM journal WHERE kind='claim'").fetchone()[0]
            self.assertEqual(note, "legacy claim")

            upgraded.execute("UPDATE settings SET current_block = 1500 WHERE id = 1")
            upgraded.commit()
            with A.transaction(upgraded):
                paid = A.claim(upgraded, owner="alice", block=1500)
            self.assertEqual(paid, 250)  # watermark 500 minus the 250 already paid
            self.assertEqual(
                int(upgraded.execute(
                    "SELECT SUM(claimed) FROM lots").fetchone()[0]), 500)
        finally:
            upgraded.close()

        # Simulate a container restart: reopen and claim the rest.
        reopened = A.connect(legacy)
        try:
            reopened.execute("UPDATE settings SET current_block = 2000 WHERE id = 1")
            reopened.commit()
            with A.transaction(reopened):
                tail = A.claim(reopened, owner="alice", block=2000)
            self.assertEqual(tail, 500)
            self.assertEqual(
                int(reopened.execute(
                    "SELECT SUM(claimed) FROM lots").fetchone()[0]), 1000)
            entries = reopened.execute(
                "SELECT amount, note FROM journal WHERE kind='claim' ORDER BY id"
            ).fetchall()
            self.assertEqual(
                [(int(r["amount"]), r["note"]) for r in entries],
                [(250, "legacy claim"), (250, "lot #1"), (500, "lot #1")],
            )
        finally:
            reopened.close()

    def test_old_two_column_partial_index_is_rebuilt_with_pos_lo(self):
        # A ledger carrying the first-generation partial index (no pos_lo key)
        # must be rebuilt on open so range pruning becomes available, while the
        # books themselves are untouched.
        legacy = os.path.join(self.tmp.name, "reindex.sqlite3")
        self._build_legacy_schema(legacy)
        # Plant the first-generation partial index with a raw connection,
        # before the application ever opens this ledger.
        raw = sqlite3.connect(legacy)
        try:
            raw.execute(
                """
                CREATE INDEX idx_lots_open ON lots(owner, grant_id)
                WHERE claimed < pos_hi - pos_lo
                """
            )
            raw.commit()
            # PRAGMA index_info columns: (seqno, cid, name); raw connection
            # returns tuples, so the key name is column 2.
            keys_before = [r[2] for r in raw.execute("PRAGMA index_info('idx_lots_open')")]
            self.assertEqual(keys_before, ["owner", "grant_id"])
        finally:
            raw.close()

        upgraded = A.connect(legacy)
        try:
            keys_after = [
                r["name"]
                for r in upgraded.execute("PRAGMA index_info('idx_lots_open')")
            ]
            self.assertEqual(keys_after, ["owner", "grant_id", "pos_lo"])
            # Reopening again is a no-op: the rebuilt key list is kept.
            upgraded.close()
            again = A.connect(legacy)
            try:
                keys_again = [
                    r["name"]
                    for r in again.execute("PRAGMA index_info('idx_lots_open')")
                ]
                self.assertEqual(keys_again, keys_after)
                # History is intact and the claim path still settles correctly.
                claimed = int(again.execute(
                    "SELECT claimed FROM lots WHERE owner='alice'").fetchone()[0])
                self.assertEqual(claimed, 250)
                again.execute("UPDATE settings SET current_block=2000 WHERE id=1")
                again.commit()
                with A.transaction(again):
                    paid = A.claim(again, owner="alice", block=2000)
                self.assertEqual(paid, 750)
            finally:
                again.close()
        finally:
            upgraded.close()


if __name__ == "__main__":
    unittest.main()
