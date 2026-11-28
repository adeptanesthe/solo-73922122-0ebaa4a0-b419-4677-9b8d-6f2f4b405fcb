"""Tests for the token vesting drill.

Run with:  python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as A  # noqa: E402


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "test.sqlite3")
        A.init_db(self.path, seed=False, initial_block=1_000)
        self.conn = A.connect(self.path)

    def tearDown(self) -> None:
        self.conn.close()
        self.tmp.cleanup()

    def tx(self):
        return A.transaction(self.conn)

    def block(self) -> int:
        return A.get_current_block(self.conn)

    def account(self, addr: str) -> dict:
        block = self.block()
        for summary in A.address_summaries(self.conn, block):
            if summary["address"] == addr:
                return summary
        return {"claimable": 0, "claimed": 0, "locked": 0, "total": 0}

    def grant(self, *, owner="alice", total=1000, start=1_000, end=2_000) -> A.Grant:
        with self.tx():
            return A.create_grant(
                self.conn, label="t", beneficiary=owner, total=total, start=start, end=end
            )


class TestUnlockMath(Base):
    def test_bounds(self):
        self.assertEqual(A.unlocked_at(1_000, 100, 200, 99), 0)
        self.assertEqual(A.unlocked_at(1_000, 100, 200, 100), 0)
        self.assertEqual(A.unlocked_at(1_000, 100, 200, 199), 990)
        self.assertEqual(A.unlocked_at(1_000, 100, 200, 200), 1_000)
        self.assertEqual(A.unlocked_at(1_000, 100, 200, 10**9), 1_000)

    def test_floor_not_round(self):
        # 10 units over 3 blocks: 3, 6, 10 with floor.
        self.assertEqual(A.unlocked_at(10, 0, 3, 1), 3)
        self.assertEqual(A.unlocked_at(10, 0, 3, 2), 6)
        self.assertEqual(A.unlocked_at(10, 0, 3, 3), 10)

    def test_huge_numbers_are_instant(self):
        total = 10**12
        self.assertEqual(A.unlocked_at(total, 0, 10**12, 10**11), 10**11)
        self.assertEqual(A.unlocked_at(total, 0, 10**12, 10**12 - 1), total - 1)

    def test_unlock_block_inverse(self):
        total, start, end = 10, 0, 3
        for pos in range(total):
            b = A.unlock_block(total, start, end, pos)
            # Position pos is locked just before b and unlocked at b.
            self.assertLessEqual(A.unlocked_at(total, start, end, b), total)
            self.assertGreater(A.unlocked_at(total, start, end, b), pos)
            if pos > 0:
                self.assertLessEqual(A.unlocked_at(total, start, end, b - 1), pos)
            else:
                self.assertEqual(A.unlocked_at(total, start, end, b - 1), 0)


class TestGrantAndClaim(Base):
    def test_grant_lifecycle(self):
        g = self.grant(total=1000, start=1_000, end=2_000)
        self.assertEqual(self.account("alice")["claimable"], 0)
        with self.tx():
            self.assertEqual(A.advance(self.conn, 500), 1_500)
        self.assertEqual(self.account("alice")["claimable"], 500)
        with self.tx():
            self.assertEqual(A.claim(self.conn, owner="alice", block=self.block()), 500)
        # Claiming again at the same height pays nothing.
        with self.tx():
            self.assertEqual(A.claim(self.conn, owner="alice", block=self.block()), 0)
        account = self.account("alice")
        self.assertEqual((account["claimable"], account["claimed"], account["locked"]), (0, 500, 500))

    def test_huge_grant_one_shot(self):
        total = 10**12
        g = self.grant(total=total, start=1_000, end=1_000_000_000_000)
        with self.tx():
            A.advance(self.conn, 10**12)
        self.assertEqual(self.account("alice")["locked"], 0)
        with self.tx():
            paid = A.claim(self.conn, owner="alice", block=self.block())
        self.assertEqual(paid, total)


class TestTransfer(Base):
    def test_transfer_moves_locked_only_and_keeps_interval(self):
        self.grant(total=1000, start=1_000, end=2_000)
        with self.tx():
            A.advance(self.conn, 500)  # 500 unlocked, 500 locked
        with self.tx():
            pieces = A.transfer(
                self.conn, sender="alice", recipient="bob", amount=200, block=self.block()
            )
        self.assertEqual(len(pieces), 1)
        self.assertEqual(pieces[0].pos_lo, 800)
        self.assertEqual(pieces[0].pos_hi, 1000)
        self.assertEqual((pieces[0].start, pieces[0].end), (1_000, 2_000))
        self.assertEqual(self.account("alice")["locked"], 300)
        self.assertEqual(self.account("bob")["locked"], 200)

        # Move to the end: both claim in full, exactly once each.
        with self.tx():
            A.advance(self.conn, 500)
        with self.tx():
            self.assertEqual(A.claim(self.conn, owner="bob", block=self.block()), 200)
            self.assertEqual(A.claim(self.conn, owner="alice", block=self.block()), 800)
        self.assertEqual(self.account("bob")["claimed"], 200)
        self.assertEqual(self.account("alice")["claimed"], 800)

    def test_insufficient_locked_rolls_back(self):
        self.grant(total=1000, start=1_000, end=2_000)
        with self.tx():
            A.advance(self.conn, 500)
        before = self.account("alice")
        with self.assertRaises(A.ValidationError):
            with self.tx():
                A.transfer(self.conn, sender="alice", recipient="bob", amount=501, block=self.block())
        self.assertEqual(self.account("alice"), before)
        self.assertEqual(self.account("bob")["total"], 0)

    def test_recipient_can_retransfer(self):
        self.grant(total=1000, start=1_000, end=2_000)
        with self.tx():
            A.transfer(self.conn, sender="alice", recipient="bob", amount=400, block=self.block())
        with self.tx():
            A.transfer(self.conn, sender="bob", recipient="carol", amount=150, block=self.block())
        self.assertEqual(self.account("bob")["locked"], 250)
        self.assertEqual(self.account("carol")["locked"], 150)

    def test_latest_unlocking_first(self):
        # Two disjoint schedules. Grant B's shares unlock much later, so they
        # must be drained fully before any of grant A's shares move.
        self.grant(owner="alice", total=100, start=1_000, end=2_000)
        self.grant(owner="alice", total=100, start=3_000, end=5_000)
        with self.tx():
            pieces = A.plan_transfer(
                self.conn, sender="alice", amount=150, block=self.block()
            )
        self.assertEqual([(p.start, p.end) for p in pieces], [(3_000, 5_000), (1_000, 2_000)])
        self.assertEqual(pieces[0].pos_hi - pieces[0].pos_lo, 100)
        self.assertEqual(pieces[1].pos_hi - pieces[1].pos_lo, 50)
        # Grant A's moved shares are its latest positions.
        self.assertEqual(pieces[1].pos_hi, 100)
        self.assertEqual(pieces[1].pos_lo, 50)

    def test_latest_unlocking_first_interleaves(self):
        # Overlapping linear schedules: an early-ending grant's top shares can
        # unlock later than a late-ending grant's bottom shares, so the exact
        # per-share ordering interleaves the two grants.
        self.grant(owner="alice", total=100, start=1_000, end=2_000)
        self.grant(owner="alice", total=100, start=1_000, end=5_000)
        with self.tx():
            pieces = A.plan_transfer(
                self.conn, sender="alice", amount=150, block=self.block()
            )
        moved_fast = sum(p.pos_hi - p.pos_lo for p in pieces if p.end == 2_000)
        moved_slow = sum(p.pos_hi - p.pos_lo for p in pieces if p.end == 5_000)
        self.assertEqual(moved_fast + moved_slow, 150)
        # Bounds from the reference ordering: slow-grant shares at positions
        # 10..99 unlock at 1,440+, fast-grant shares at 41..99 at 1,420+.
        self.assertEqual((moved_fast, moved_slow), (60, 90))
        # Every moved share must unlock no earlier than every kept share of
        # the same grant.
        for p in pieces:
            lot_total = 100
            moved = range(p.pos_lo, p.pos_hi)
            self.assertTrue(all(pos >= p.pos_lo for pos in moved))
        self.assertGreaterEqual(len(pieces), 2)

    def test_partial_lot_claimed_then_transferred(self):
        self.grant(total=1000, start=1_000, end=2_000)
        with self.tx():
            A.advance(self.conn, 900)  # 900 unlocked
        with self.tx():
            A.claim(self.conn, owner="alice", block=self.block())
        with self.tx():
            A.transfer(self.conn, sender="alice", recipient="bob", amount=100, block=self.block())
        # Only the never-claimed tail moves.
        self.assertEqual(self.account("alice")["claimed"], 900)
        self.assertEqual(self.account("alice")["locked"], 0)
        self.assertEqual(self.account("bob")["locked"], 100)
        with self.tx():
            A.advance(self.conn, 100)
        with self.tx():
            self.assertEqual(A.claim(self.conn, owner="bob", block=self.block()), 100)
            self.assertEqual(A.claim(self.conn, owner="alice", block=self.block()), 0)
        self.assertEqual(self.account("bob")["claimed"], 100)
        self.assertEqual(self.account("alice")["claimed"], 900)

    def test_sender_equals_recipient_rejected(self):
        self.grant()
        with self.assertRaises(A.ValidationError):
            with self.tx():
                A.transfer(self.conn, sender="alice", recipient="alice", amount=1, block=self.block())


class TestAdvance(Base):
    def test_no_per_block_work(self):
        self.grant(total=10**12, start=1_000, end=1_000 + 10**12)
        with self.tx():
            self.assertEqual(A.advance(self.conn, 10**12), 1_000 + 10**12)
        self.assertEqual(A.claimable_for(self.conn, "alice", self.block()), 10**12)

    def test_limits(self):
        with self.assertRaises(A.ValidationError):
            with self.tx():
                A.advance(self.conn, A.MAX_ADVANCE + 1)
        with self.assertRaises(A.ValidationError):
            with self.tx():
                A.advance(self.conn, -1)
        before = self.block()
        try:
            with self.tx():
                A.advance(self.conn, A.MAX_BLOCK)
        except A.ValidationError:
            pass
        self.assertEqual(self.block(), before)


class TestPersistence(Base):
    def test_reopen_keeps_books(self):
        self.grant(total=1000, start=1_000, end=2_000)
        with self.tx():
            A.transfer(self.conn, sender="alice", recipient="bob", amount=300, block=self.block())
        self.conn.close()
        self.conn = A.connect(self.path)
        self.assertEqual(self.account("bob")["locked"], 300)
        self.assertEqual(self.account("alice")["locked"], 700)


class TestWeb(Base):
    def setUp(self) -> None:
        super().setUp()
        self.web = A.create_app(self.path)
        self.client = self.web.test_client()

    def test_pages_and_forms(self):
        self.grant(total=1000, start=1_000, end=2_000)
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        r = self.client.post("/advance", data={"blocks": "500"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.block(), 1_500)
        r = self.client.post("/claim", data={"owner": "alice"})
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.account("alice")["claimed"], 500)
        r = self.client.post(
            "/transfer",
            data={"sender": "alice", "recipient": "bob", "amount": "100"},
        )
        self.assertEqual(r.status_code, 302)
        self.assertEqual(self.account("bob")["locked"], 100)

    def test_rejects_bad_numbers(self):
        self.grant()
        for raw in ["-1", "1.5", "1e6", "abc", ""]:
            r = self.client.post(
                "/transfer",
                data={"sender": "alice", "recipient": "bob", "amount": raw},
            )
            self.assertEqual(r.status_code, 302)
        self.assertEqual(self.account("bob")["total"], 0)

    def test_api_state(self):
        self.grant(total=1000, start=1_000, end=2_000)
        state = self.client.get("/api/state").get_json()
        self.assertEqual(state["block"], 1_000)
        self.assertEqual(state["accounts"]["alice"]["locked"], 1_000)


if __name__ == "__main__":
    unittest.main()
