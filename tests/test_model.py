"""Randomised cross-check against a naive per-share reference model.

The reference model keeps one entry per individual share and unlocks it by
asking "has the cumulative watermark reached this position yet?".  It is far
too slow for production (the app must handle 10^12 units) but it is exactly
the spec, so it makes a good oracle for small datasets.

Each trial creates several grants with overlapping schedules so that
"latest-unlocking first" has to interleave lots from different grants.
"""

from __future__ import annotations

import os
import random
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as A  # noqa: E402


class ReferenceGrant:
    def __init__(self, total: int, start: int, end: int, owner: str):
        self.total = total
        self.start = start
        self.end = end
        self.owner = [owner] * total
        self.claimed = [False] * total

    def is_unlocked(self, position: int, block: int) -> bool:
        if block <= self.start:
            return False
        if block >= self.end:
            return True
        return position < self.total * (block - self.start) // (self.end - self.start)

    def unlock_block(self, position: int, block_cap: int) -> int:
        # Exact height for this single share, by the same ceil formula.
        return min(
            self.end,
            self.start + ((position + 1) * (self.end - self.start) + self.total - 1) // self.total,
        )


class Reference:
    def __init__(self) -> None:
        self.grants: list[ReferenceGrant] = []
        self.block = 0

    def add(self, total: int, start: int, end: int, owner: str) -> None:
        self.grants.append(ReferenceGrant(total, start, end, owner))

    def totals(self, owner: str) -> tuple[int, int, int]:
        claimable = claimed = locked = 0
        for g in self.grants:
            for p in range(g.total):
                if g.owner[p] != owner:
                    continue
                if g.claimed[p]:
                    claimed += 1
                elif g.is_unlocked(p, self.block):
                    claimable += 1
                else:
                    locked += 1
        return claimable, claimed, locked

    def transfer(self, sender: str, recipient: str, amount: int) -> bool:
        held = [
            (g, p)
            for g in self.grants
            for p in range(g.total)
            if g.owner[p] == sender and not g.is_unlocked(p, self.block)
        ]
        if len(held) < amount:
            return False
        held.sort(key=lambda gp: (gp[0].unlock_block(gp[1], self.block), gp[1]), reverse=True)
        for g, p in held[:amount]:
            g.owner[p] = recipient
        return True

    def claim(self, owner: str) -> int:
        paid = 0
        for g in self.grants:
            for p in range(g.total):
                if g.owner[p] == owner and g.is_unlocked(p, self.block) and not g.claimed[p]:
                    g.claimed[p] = True
                    paid += 1
        return paid


def snapshot(conn: A.sqlite3.Connection, block: int) -> dict[str, tuple[int, int, int]]:
    return {
        s["address"]: (s["claimable"], s["claimed"], s["locked"])
        for s in A.address_summaries(conn, block)
    }


class TestRandomisedAgainstReference(unittest.TestCase):
    def _run_trial(self, rng: random.Random, trial: int, grants: int) -> None:
        owners = ["alice", "bob", "carol", "dave"]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, f"model{trial}.sqlite3")
        A.init_db(path, seed=False, initial_block=1_000)
        conn = A.connect(path)
        self.addCleanup(conn.close)

        ref = Reference()
        ref.block = 1_000
        for i in range(grants):
            total = rng.randint(1, 25)
            start = rng.randint(980, 1_020) + rng.randint(0, 20)
            end = start + rng.randint(1, 40)
            owner = rng.choice(owners)
            with A.transaction(conn):
                A.create_grant(
                    conn, label=f"g{i}", beneficiary=owner, total=total, start=start, end=end
                )
            ref.add(total, start, end, owner)

        for step in range(80):
            op = rng.choice(["advance", "transfer", "claim", "claim"])
            if op == "advance":
                n = rng.randint(0, 8)
                with A.transaction(conn):
                    A.advance(conn, n)
                ref.block += n
            elif op == "claim":
                owner = rng.choice(owners)
                expected = ref.claim(owner)
                with A.transaction(conn):
                    paid = A.claim(conn, owner=owner, block=ref.block)
                self.assertEqual(paid, expected, f"trial {trial} step {step} claim {owner}")
            else:
                sender = rng.choice(owners)
                recipient = rng.choice(owners)
                if sender == recipient:
                    continue
                amount = rng.randint(1, 30)
                ok = ref.transfer(sender, recipient, amount)
                before = snapshot(conn, ref.block)
                try:
                    with A.transaction(conn):
                        A.transfer(
                            conn,
                            sender=sender,
                            recipient=recipient,
                            amount=amount,
                            block=ref.block,
                        )
                except A.ValidationError:
                    self.assertFalse(ok, f"trial {trial} step {step}: refused a valid transfer")
                    self.assertEqual(snapshot(conn, ref.block), before)
                else:
                    self.assertTrue(ok, f"trial {trial} step {step}: accepted an invalid transfer")

            expected = {}
            for owner in owners:
                triple = ref.totals(owner)
                if any(triple):
                    expected[owner] = triple
            self.assertEqual(snapshot(conn, ref.block), expected, f"trial {trial} step {step} {op}")

        final = snapshot(conn, ref.block)
        self.assertEqual(
            sum(v[0] + v[1] + v[2] for v in final.values()),
            sum(g.total for g in ref.grants),
        )

    def test_single_grant(self):
        self._run_trial(random.Random(20261128), 0, grants=1)

    def test_overlapping_grants(self):
        for trial in range(1, 7):
            self._run_trial(random.Random(1000 + trial), trial, grants=4)


if __name__ == "__main__":
    unittest.main()
