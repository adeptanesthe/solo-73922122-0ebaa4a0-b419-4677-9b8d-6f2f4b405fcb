"""Token vesting drill page.

A small, self-contained Flask app for finance to rehearse transferring and
claiming synthetic grant allocations. Money is stored as integer base units
(the token's smallest denomination); no floating point is involved anywhere in
the accounting path.

Domain model
------------

A grant is ``total`` shares vested linearly from ``start_block`` to
``end_block``.  At any block ``b`` the number of unlocked shares is::

    u(b) = 0                                          if b <= start
    u(b) = total                                      if b >= end
    u(b) = total * (b - start) // (end - start)       otherwise

Shares are conceptually ordered by their unlock block: the first
``u(b)`` shares of the grant are unlocked at ``b``, the rest are locked.  A
*lot* is a contiguous range ``[pos_lo, pos_hi)`` of a grant's share sequence,
held by one owner.  This makes "the recipient keeps the original unlock
blocks" literal: transferring shares moves a range of positions, it does not
reschedule them.

Blocks, transfers and claims all operate on the books as they stood when the
operation took effect.  A transfer only consumes the locked tail (the
latest-unlocking shares) of the sender's lots, latest-unlocking lot first.
Each lot tracks how much of it has been claimed, so any one share is paid at
most once.

Everything is O(lots touched) per operation: neither the grant size nor the
number of blocks advanced is iterated over, so 10^12-unit grants and 10^12
block advances are instant.  A claim locates its owner's lots through the
partial index ``idx_lots_open`` on ``(owner, grant_id, pos_lo)``: fully
claimed lots are absent from the index entirely, and the sargable
``pos_lo < unlock_watermark`` range ends the index scan at the unlock
boundary, so still-locked lots are never read.  Its lookup and arithmetic
cost therefore grows only with the number of segments actually paid in that
claim.  Advancing the block height changes one counter and writes one
journal row: it neither scans lots nor updates anything per block.
"""

from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator

from flask import Flask, flash, g, redirect, render_template, request, url_for

APP_TITLE = "代币归属演练"

DEFAULT_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "vesting.sqlite3")

MAX_AMOUNT = 10**12          # grant size / single transfer ceiling (base units)
MAX_ADVANCE = 10**12         # single block-height advance ceiling
MAX_BLOCK = 10**15           # absolute block-height ceiling for the drill

SEED_ADDRESS = "treasury-drill"
SEED_LABEL = "样例拨款：市场推广池（300,000 块线性归属）"


class ValidationError(Exception):
    """A user-facing validation failure."""


# ---------------------------------------------------------------------------
# Input parsing
# ---------------------------------------------------------------------------


def parse_uint(
    raw: str | None,
    field: str,
    *,
    allow_zero: bool = True,
    max_value: int = MAX_AMOUNT,
) -> int:
    """Parse a non-negative integer without ever going through float."""
    text = (raw or "").strip()
    if not text:
        raise ValidationError(f"{field}不能为空")
    if not re.fullmatch(r"[0-9]+", text):
        raise ValidationError(f"{field}必须是非负整数（只填数字，不带符号、逗号或小数）")
    value = int(text)
    if not allow_zero and value == 0:
        raise ValidationError(f"{field}必须大于 0")
    if value > max_value:
        raise ValidationError(f"{field}超出允许范围（最大 {max_value:,}）")
    return value


ADDRESS_RE = re.compile(r"[A-Za-z0-9:_-]{1,80}")


def parse_address(raw: str | None, field: str = "地址") -> str:
    text = (raw or "").strip()
    if not text:
        raise ValidationError(f"{field}不能为空")
    # Deliberately permissive: the drill accepts readable labels as addresses
    # (e.g. "treasury-drill"), not only hex chains.
    if not ADDRESS_RE.fullmatch(text):
        raise ValidationError(f"{field}只允许 1–80 位字母、数字、下划线、冒号和连字符")
    return text


# ---------------------------------------------------------------------------
# Domain maths
# ---------------------------------------------------------------------------


def unlocked_at(total: int, start: int, end: int, block: int) -> int:
    """Cumulative unlocked shares at ``block``. O(1), integer-only."""
    if block <= start:
        return 0
    if block >= end:
        return total
    return total * (block - start) // (end - start)


def unlock_block(total: int, start: int, end: int, position: int) -> int:
    """Block at which the share at 0-based ``position`` becomes unlocked.

    Position ``p`` is unlocked once the cumulative watermark reaches ``p+1``::

        floor(total * (b-start)/(end-start)) >= p+1
        <=> b >= start + ceil((p+1)*(end-start)/total)
    """
    span = end - start
    return min(end, start + ((position + 1) * span + total - 1) // total)


@dataclass(frozen=True)
class Grant:
    id: int
    label: str
    beneficiary: str
    total: int
    start: int
    end: int
    created_at: str

    def unlocked(self, block: int) -> int:
        return unlocked_at(self.total, self.start, self.end, block)

    def unlock_block(self, position: int) -> int:
        return unlock_block(self.total, self.start, self.end, position)


@dataclass(frozen=True)
class Lot:
    id: int
    grant: Grant
    owner: str
    pos_lo: int
    pos_hi: int

    @property
    def size(self) -> int:
        return self.pos_hi - self.pos_lo

    def unlocked(self, block: int) -> int:
        watermark = self.grant.unlocked(block)
        return min(self.size, max(0, watermark - self.pos_lo))

    def locked(self, block: int) -> int:
        return self.size - self.unlocked(block)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    current_block INTEGER NOT NULL CHECK (current_block >= 0)
);

CREATE TABLE IF NOT EXISTS grants (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    label        TEXT NOT NULL DEFAULT '',
    beneficiary  TEXT NOT NULL,
    total        INTEGER NOT NULL CHECK (total > 0),
    start_block  INTEGER NOT NULL CHECK (start_block >= 0),
    end_block    INTEGER NOT NULL CHECK (end_block > start_block),
    created_at   TEXT NOT NULL
);

-- Each lot is a contiguous range [pos_lo, pos_hi) of its grant's share
-- sequence. Lots of one grant always partition [0, total) with no overlap.
CREATE TABLE IF NOT EXISTS lots (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    grant_id      INTEGER NOT NULL REFERENCES grants(id),
    owner         TEXT NOT NULL,
    pos_lo        INTEGER NOT NULL CHECK (pos_lo >= 0),
    pos_hi        INTEGER NOT NULL CHECK (pos_hi > 0),
    claimed       INTEGER NOT NULL DEFAULT 0 CHECK (claimed >= 0),
    created_block INTEGER NOT NULL,
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_lots_owner ON lots(owner);
CREATE INDEX IF NOT EXISTS idx_lots_grant ON lots(grant_id);
-- Composite seek key for owner-then-grant lookups over every lot.
CREATE INDEX IF NOT EXISTS idx_lots_owner_grant ON lots(owner, grant_id);
-- The claim path's working index.  It is partial (only lots that still hold
-- unclaimed shares are indexed, so fully claimed lots are skipped at the
-- storage layer) and carries ``pos_lo`` as its last key: within one grant the
-- payable lots are a position prefix, so the sargable predicate
-- ``pos_lo < unlock_watermark`` lets the engine stop the index range scan at
-- the watermark instead of walking every open lot.  ``CREATE INDEX IF NOT
-- EXISTS`` makes this an automatic, non-destructive upgrade on any older
-- ledger; connect() additionally rebuilds it if an older two-column copy
-- without ``pos_lo`` is found.
CREATE INDEX IF NOT EXISTS idx_lots_open
    ON lots(owner, grant_id, pos_lo)
    WHERE claimed < pos_hi - pos_lo;

-- Append-only journal of every value movement, for audit.
CREATE TABLE IF NOT EXISTS journal (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    at            TEXT NOT NULL,
    block         INTEGER NOT NULL,
    kind          TEXT NOT NULL CHECK (kind IN ('grant', 'advance', 'transfer', 'claim')),
    grant_id      INTEGER,
    from_addr     TEXT,
    to_addr       TEXT,
    amount        INTEGER NOT NULL,
    start_block   INTEGER,
    end_block     INTEGER,
    pos_lo        INTEGER,
    pos_hi        INTEGER,
    note          TEXT NOT NULL DEFAULT ''
);

CREATE TRIGGER IF NOT EXISTS lots_range_guard
BEFORE INSERT ON lots
WHEN NEW.pos_hi <= NEW.pos_lo
BEGIN
    SELECT RAISE(ABORT, 'lot range must be non-empty');
END;

CREATE TRIGGER IF NOT EXISTS lots_claimed_guard
BEFORE UPDATE OF claimed ON lots
WHEN NEW.claimed > NEW.pos_hi - NEW.pos_lo
BEGIN
    SELECT RAISE(ABORT, 'claimed cannot exceed lot size');
END;

-- Shrinking a lot from the top (the transfer path) must never cut into
-- positions that were already paid out.
CREATE TRIGGER IF NOT EXISTS lots_shrink_guard
BEFORE UPDATE OF pos_hi ON lots
WHEN NEW.pos_hi <= NEW.pos_lo OR NEW.claimed > NEW.pos_hi - NEW.pos_lo
BEGIN
    SELECT RAISE(ABORT, 'lot shrink would lose claimed shares');
END;
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _migrate_open_index(conn: sqlite3.Connection) -> None:
    """Rebuild ``idx_lots_open`` if an older copy lacks the ``pos_lo`` key.

    The first version of the partial index was keyed on ``(owner, grant_id)``
    only, which cannot range-prune locked lots by position.  The stored CREATE
    statement always mentions ``pos_lo`` inside its WHERE clause, so the key
    columns are read through ``PRAGMA index_info`` rather than matched as text.
    Rebuilding is a one-time operation guarded by the index's key list;
    ordinary connections do no DDL at all.
    """
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = 'idx_lots_open'"
    ).fetchone()
    if exists is None:
        return  # SCHEMA's CREATE INDEX IF NOT EXISTS already built the new one
    key_columns = [
        row["name"]
        for row in conn.execute("PRAGMA index_info('idx_lots_open')")
    ]
    if key_columns != ["owner", "grant_id", "pos_lo"]:
        conn.execute("DROP INDEX idx_lots_open")
        conn.execute(
            """
            CREATE INDEX idx_lots_open
                ON lots(owner, grant_id, pos_lo)
                WHERE claimed < pos_hi - pos_lo
            """
        )


def connect(path: str) -> sqlite3.Connection:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    _migrate_open_index(conn)
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Serialise writers with BEGIN IMMEDIATE so two tabs cannot double-spend."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------


def get_current_block(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT current_block FROM settings WHERE id = 1").fetchone()
    if row is None:
        raise RuntimeError("database is not initialised")
    return int(row["current_block"])


def _grant(row: sqlite3.Row) -> Grant:
    return Grant(
        id=int(row["id"]),
        label=row["label"],
        beneficiary=row["beneficiary"],
        total=int(row["total"]),
        start=int(row["start_block"]),
        end=int(row["end_block"]),
        created_at=row["created_at"],
    )


def list_grants(conn: sqlite3.Connection) -> list[Grant]:
    return [
        _grant(r)
        for r in conn.execute("SELECT * FROM grants ORDER BY id DESC LIMIT 50")
    ]


def get_grant(conn: sqlite3.Connection, grant_id: int) -> Grant:
    row = conn.execute("SELECT * FROM grants WHERE id = ?", (grant_id,)).fetchone()
    if row is None:
        raise ValidationError(f"拨款 #{grant_id} 不存在")
    return _grant(row)


def list_lots(
    conn: sqlite3.Connection, *, owner: str | None = None
) -> list[tuple[Lot, int]]:
    sql = """
        SELECT l.*, g.label, g.beneficiary, g.total AS g_total,
               g.start_block, g.end_block, g.created_at AS g_created_at
        FROM lots l JOIN grants g ON g.id = l.grant_id
    """
    args: list[object] = []
    if owner is not None:
        sql += " WHERE l.owner = ?"
        args.append(owner)
    sql += " ORDER BY l.pos_lo ASC, l.id ASC"
    out: list[tuple[Lot, int]] = []
    for row in conn.execute(sql, args):
        grant = Grant(
            id=int(row["grant_id"]),
            label=row["label"],
            beneficiary=row["beneficiary"],
            total=int(row["g_total"]),
            start=int(row["start_block"]),
            end=int(row["end_block"]),
            created_at=row["g_created_at"],
        )
        lot = Lot(
            id=int(row["id"]),
            grant=grant,
            owner=row["owner"],
            pos_lo=int(row["pos_lo"]),
            pos_hi=int(row["pos_hi"]),
        )
        out.append((lot, int(row["claimed"])))
    return out


def address_summaries(conn: sqlite3.Connection, block: int) -> list[dict]:
    accounts: dict[str, dict] = {}
    for lot, claimed in list_lots(conn):
        acc = accounts.setdefault(
            lot.owner,
            {"address": lot.owner, "claimable": 0, "claimed": 0, "locked": 0, "total": 0},
        )
        unlocked = lot.unlocked(block)
        acc["claimable"] += max(0, unlocked - claimed)
        acc["claimed"] += claimed
        acc["locked"] += lot.size - unlocked
        acc["total"] += lot.size
    return sorted(accounts.values(), key=lambda a: a["address"])


def claimable_for(conn: sqlite3.Connection, owner: str, block: int) -> int:
    total = 0
    for lot, claimed in list_lots(conn, owner=owner):
        total += max(0, lot.unlocked(block) - claimed)
    return total


# ---------------------------------------------------------------------------
# Operations
# ---------------------------------------------------------------------------


def create_grant(
    conn: sqlite3.Connection,
    *,
    label: str,
    beneficiary: str,
    total: int,
    start: int,
    end: int,
) -> Grant:
    if end <= start:
        raise ValidationError("终止块必须大于起始块")
    if total <= 0:
        raise ValidationError("拨款金额必须大于 0")
    block = get_current_block(conn)
    now = utcnow()
    cur = conn.execute(
        """
        INSERT INTO grants (label, beneficiary, total, start_block, end_block, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (label, beneficiary, total, start, end, now),
    )
    grant_id = int(cur.lastrowid)
    conn.execute(
        """
        INSERT INTO lots (grant_id, owner, pos_lo, pos_hi, claimed, created_block, created_at)
        VALUES (?, ?, 0, ?, 0, ?, ?)
        """,
        (grant_id, beneficiary, total, block, now),
    )
    conn.execute(
        """
        INSERT INTO journal
            (at, block, kind, grant_id, from_addr, to_addr, amount,
             start_block, end_block, pos_lo, pos_hi, note)
        VALUES (?, ?, 'grant', ?, NULL, ?, ?, ?, ?, 0, ?, ?)
        """,
        (now, block, grant_id, beneficiary, total, start, end, total, label),
    )
    return get_grant(conn, grant_id)


def advance(conn: sqlite3.Connection, blocks: int) -> int:
    """Move the chain head by ``blocks``. Only a counter changes."""
    if blocks < 0:
        raise ValidationError("推进块数不能为负数")
    if blocks > MAX_ADVANCE:
        raise ValidationError(f"单次推进不能超过 {MAX_ADVANCE:,} 块")
    start = get_current_block(conn)
    new_block = start + blocks
    if new_block > MAX_BLOCK:
        raise ValidationError(f"块高不能超过 {MAX_BLOCK:,}")
    conn.execute("UPDATE settings SET current_block = ? WHERE id = 1", (new_block,))
    conn.execute(
        """
        INSERT INTO journal
            (at, block, kind, grant_id, from_addr, to_addr, amount,
             start_block, end_block, pos_lo, pos_hi, note)
        VALUES (?, ?, 'advance', NULL, NULL, NULL, ?, NULL, NULL, NULL, NULL, ?)
        """,
        (utcnow(), new_block, blocks, f"{start:,} -> {new_block:,}"),
    )
    return new_block


@dataclass(frozen=True)
class TransferPiece:
    lot_id: int
    grant_id: int
    pos_lo: int
    pos_hi: int
    start: int
    end: int


def plan_transfer(
    conn: sqlite3.Connection, *, sender: str, amount: int, block: int
) -> list[TransferPiece]:
    """Pick the latest-unlocking locked shares of ``sender`` for transfer.

    Every locked share is ranked by the block at which it unlocks; the highest
    unlock blocks are consumed first.  Within a lot, unlock height is
    non-decreasing in position, so the number of a lot's positions unlocking at
    or before height ``H`` is exactly ``unlocked_at(..., H)`` -- the same O(1)
    formula the rest of the app uses.  That lets us binary-search the cut
    height ``H`` instead of walking shares, then split each lot at the matching
    position.  Cost is O(lots * log(end - start)), independent of grant size.

    Raises before any write if there are not enough locked shares, so a
    rejected transfer leaves the books untouched.
    """
    if amount <= 0:
        raise ValidationError("转让金额必须大于 0")

    lots = list_lots(conn, owner=sender)
    # Locked window of each lot: positions [lo, hi) that are still locked.
    windows: list[tuple[Lot, int, int]] = []
    total_locked = 0
    for lot, _claimed in lots:
        lo = max(lot.pos_lo, lot.grant.unlocked(block))
        hi = lot.pos_hi
        if hi <= lo:
            continue
        windows.append((lot, lo, hi))
        total_locked += hi - lo
    if total_locked < amount:
        raise ValidationError(
            f"未解锁份额不足：还差 {amount - total_locked:,} 个最小单位；本次转让整笔退回，账面未变"
        )

    def takes_above(lot: Lot, lo: int, hi: int, height: int) -> int:
        """How many positions in [lo, hi) unlock strictly after ``height``."""
        start = lot.grant.start
        end = lot.grant.end
        total = lot.grant.total
        cut = unlocked_at(total, start, end, height)  # positions < cut unlock at <= height
        return max(0, hi - max(lo, cut))

    # Smallest height H such that strictly-later unlocks number fewer than
    # ``amount``.  All shares above H are taken, plus part of the ties at H.
    low, high = 0, max(lot.grant.end for lot, _lo, _hi in windows)
    while low < high:
        mid = (low + high) // 2
        count = sum(takes_above(lot, lo, hi, mid) for lot, lo, hi in windows)
        if count >= amount:
            low = mid + 1
        else:
            high = mid
    height = low

    remaining = amount
    pieces: list[TransferPiece] = []
    # Emit highest-unlock bands first so the UI/audit shows the latest-unlocking
    # lots at the top; within a lot always take from the top of its window.
    windows.sort(key=lambda w: (w[0].grant.unlock_block(w[2] - 1), w[0].id), reverse=True)
    for lot, lo, hi in windows:
        if remaining == 0:
            break
        strict = takes_above(lot, lo, hi, height)
        take = min(strict, remaining)
        if take:
            # Shares unlocking strictly after ``height`` form the top of the
            # lot's locked window, so the piece is a contiguous suffix.
            pieces.append(
                TransferPiece(
                    lot_id=lot.id,
                    grant_id=lot.grant.id,
                    pos_lo=hi - take,
                    pos_hi=hi,
                    start=lot.grant.start,
                    end=lot.grant.end,
                )
            )
            remaining -= take
            if remaining == 0:
                break
        # Shares unlocking exactly at ``height`` occupy
        # [watermark(height-1), watermark(height)).  Take from the top of that
        # band; the strict suffix above it has already been carved off.
        band_lo = max(lo, lot.grant.unlocked(height - 1))
        band_hi = min(hi, lot.grant.unlocked(height))
        if band_hi <= band_lo:
            continue
        take = min(band_hi - band_lo, remaining)
        if take:
            pieces.append(
                TransferPiece(
                    lot_id=lot.id,
                    grant_id=lot.grant.id,
                    pos_lo=band_hi - take,
                    pos_hi=band_hi,
                    start=lot.grant.start,
                    end=lot.grant.end,
                )
            )
            remaining -= take

    if remaining:
        # Should be unreachable: total_locked >= amount by construction.
        raise RuntimeError("internal error: transfer planner left a shortfall")
    return _merge_pieces(pieces)


def _merge_pieces(pieces: list[TransferPiece]) -> list[TransferPiece]:
    """Join adjacent pieces of the same lot into one contiguous range.

    Pieces for one lot are produced top-down (strict suffix, then the
    equal-height band just below it), which can mean a later piece sits
    directly beneath an earlier one.  Both directions are merged, and the
    caller's order (highest unlocks first) is preserved.
    """
    merged: list[TransferPiece] = []
    for piece in pieces:
        target = None
        for i in range(len(merged) - 1, -1, -1):
            prev = merged[i]
            if prev.lot_id != piece.lot_id:
                continue
            if prev.pos_hi == piece.pos_lo or prev.pos_lo == piece.pos_hi:
                target = i
            break
        if target is None:
            merged.append(piece)
            continue
        prev = merged[target]
        merged[target] = TransferPiece(
            lot_id=prev.lot_id,
            grant_id=prev.grant_id,
            pos_lo=min(prev.pos_lo, piece.pos_lo),
            pos_hi=max(prev.pos_hi, piece.pos_hi),
            start=prev.start,
            end=prev.end,
        )
    return merged


def apply_transfer(
    conn: sqlite3.Connection, *, sender: str, recipient: str, pieces: list[TransferPiece], block: int
) -> None:
    now = utcnow()
    for piece in pieces:
        take = piece.pos_hi - piece.pos_lo
        row = conn.execute(
            "SELECT pos_lo, pos_hi, claimed FROM lots WHERE id = ? AND owner = ?",
            (piece.lot_id, sender),
        ).fetchone()
        if row is None:
            raise RuntimeError("lot vanished during transfer")
        pos_lo, pos_hi = int(row["pos_lo"]), int(row["pos_hi"])
        claimed = int(row["claimed"])
        if piece.pos_lo < pos_lo or piece.pos_hi > pos_hi:
            raise RuntimeError("transfer plan no longer matches the lot")
        if piece.pos_lo == pos_lo:
            # Consuming the whole lot is only legitimate when nothing in it
            # has been claimed (its shares were entirely locked).
            if claimed != 0:
                raise RuntimeError("refusing to move a lot with claimed shares")
            conn.execute("DELETE FROM lots WHERE id = ?", (piece.lot_id,))
        else:
            conn.execute("UPDATE lots SET pos_hi = ? WHERE id = ?", (piece.pos_lo, piece.lot_id))
        conn.execute(
            """
            INSERT INTO lots (grant_id, owner, pos_lo, pos_hi, claimed, created_block, created_at)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (piece.grant_id, recipient, piece.pos_lo, piece.pos_hi, block, now),
        )
        conn.execute(
            """
            INSERT INTO journal
                (at, block, kind, grant_id, from_addr, to_addr, amount,
                 start_block, end_block, pos_lo, pos_hi, note)
            VALUES (?, ?, 'transfer', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                block,
                piece.grant_id,
                sender,
                recipient,
                take,
                piece.start,
                piece.end,
                piece.pos_lo,
                piece.pos_hi,
                f"lot #{piece.lot_id}",
            ),
        )


def transfer(
    conn: sqlite3.Connection, *, sender: str, recipient: str, amount: int, block: int
) -> list[TransferPiece]:
    if sender == recipient:
        raise ValidationError("出让地址和受让地址不能相同")
    pieces = plan_transfer(conn, sender=sender, amount=amount, block=block)
    apply_transfer(conn, sender=sender, recipient=recipient, pieces=pieces, block=block)
    return pieces


def _claimable_lot_rows(conn: sqlite3.Connection, owner: str, block: int) -> list[sqlite3.Row]:
    """Lots of ``owner`` with an unlocked-but-unclaimed balance at ``block``.

    Fully claimed lots and lots with no unlocked amount never leave the
    database engine: both are filtered by index predicates, so the result set
    -- and every Python-level computation below -- grows only with the number
    of segments actually paid this time.

    Two index-driven steps, neither of which walks share positions or blocks:

    1. Distinct open grants of the owner, via the partial index
       ``idx_lots_open``.  Grants whose vesting has not started are skipped
       here with a plain integer compare, so their watermark is never computed.
    2. One unlock watermark per distinct grant, computed in Python with
       arbitrary-precision integers.  The watermark multiplication cannot live
       in SQL: SQLite would promote products past int64 (up to
       ``MAX_BLOCK * MAX_AMOUNT`` = 10^27) to REAL, breaking the integer-only
       accounting rule.  The watermarks are joined back and the open lots are
       reached through the index on ``(owner, grant_id, pos_lo)``: the
       sargable ``pos_lo < watermark`` terminates the index range at the
       unlock boundary, so still-locked segments are never scanned.  The exact
       predicate ``watermark > pos_lo + claimed`` then filters the at-most-one
       boundary lot of each grant and stays 64-bit-safe in every comparison.
    """
    grant_rows = conn.execute(
        """
        SELECT DISTINCT l.grant_id AS grant_id,
               g.total AS total, g.start_block AS start_block, g.end_block AS end_block
        FROM lots l JOIN grants g ON g.id = l.grant_id
        WHERE l.owner = ?
          AND l.claimed < l.pos_hi - l.pos_lo
          AND ? > g.start_block
        """,
        (owner, block),
    ).fetchall()
    if not grant_rows:
        return []

    watermarks = [
        (
            int(row["grant_id"]),
            unlocked_at(int(row["total"]), int(row["start_block"]), int(row["end_block"]), block),
        )
        for row in grant_rows
    ]
    values_sql = ", ".join("(?, ?)" for _ in watermarks)
    params: list[object] = [v for pair in watermarks for v in pair]
    params.append(owner)
    return conn.execute(
        f"""
        WITH wm(grant_id, watermark) AS (VALUES {values_sql})
        SELECT l.id AS lot_id, l.grant_id AS grant_id, l.pos_lo AS pos_lo,
               l.pos_hi AS pos_hi, l.claimed AS claimed,
               g.total AS g_total, g.start_block AS start_block,
               g.end_block AS end_block, g.label AS label,
               g.beneficiary AS beneficiary, g.created_at AS g_created_at,
               wm.watermark AS watermark
        FROM lots l
        JOIN grants g ON g.id = l.grant_id
        JOIN wm ON wm.grant_id = l.grant_id
        WHERE l.owner = ?
          AND l.claimed < l.pos_hi - l.pos_lo
          AND l.pos_lo < wm.watermark
          AND wm.watermark > l.pos_lo + l.claimed
        """,
        params,
    ).fetchall()


def claim(conn: sqlite3.Connection, *, owner: str, block: int) -> int:
    """Pay every unlocked-but-unclaimed share owned by ``owner`` in one go.

    The candidate set comes from :func:`_claimable_lot_rows`, so lots that are
    fully claimed or still fully locked are skipped inside the database rather
    than instantiated or recomputed in Python.  Only the segments actually
    payable now are updated, one row and one journal entry each.  Accounting
    stays integer-only throughout, and a single grant of 10^12 base units is
    still settled by one payment.
    """
    now = utcnow()
    paid = 0
    for row in _claimable_lot_rows(conn, owner, block):
        lot_id = int(row["lot_id"])
        pos_lo, pos_hi = int(row["pos_lo"]), int(row["pos_hi"])
        claimed, watermark = int(row["claimed"]), int(row["watermark"])
        # watermark > pos_lo + claimed guarantees a positive amount here;
        # min() mirrors Lot.unlocked() when the watermark passes the lot end.
        payable = min(pos_hi - pos_lo, watermark - pos_lo) - claimed
        if payable <= 0:
            # Defensive: the SQL predicate should make this unreachable.
            continue
        cur = conn.execute(
            "UPDATE lots SET claimed = claimed + ? WHERE id = ?",
            (payable, lot_id),
        )
        if cur.rowcount != 1:
            raise RuntimeError(f"claim update touched {cur.rowcount} rows for lot {lot_id}")
        conn.execute(
            """
            INSERT INTO journal
                (at, block, kind, grant_id, from_addr, to_addr, amount,
                 start_block, end_block, pos_lo, pos_hi, note)
            VALUES (?, ?, 'claim', ?, NULL, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now,
                block,
                int(row["grant_id"]),
                owner,
                payable,
                int(row["start_block"]),
                int(row["end_block"]),
                pos_lo,
                pos_hi,
                f"lot #{lot_id}",
            ),
        )
        paid += payable
    return paid


# ---------------------------------------------------------------------------
# Initialisation / sample data
# ---------------------------------------------------------------------------


def init_db(path: str = DEFAULT_DB, *, seed: bool = True, initial_block: int = 1_000_000) -> None:
    conn = connect(path)
    try:
        with transaction(conn):
            row = conn.execute("SELECT COUNT(*) AS n FROM settings").fetchone()
            if row is not None and int(row["n"]) > 0:
                return
            conn.execute(
                "INSERT INTO settings (id, current_block) VALUES (1, ?)", (initial_block,)
            )
            if seed:
                _seed(conn, initial_block)
    finally:
        conn.close()


def _seed(conn: sqlite3.Connection, block: int) -> None:
    """A sample grant that exercises claiming, transferring and further claims.

    At the initial height one third of the grant is already unlocked, so the
    treasury account can claim immediately, transfer part of the remaining
    locked tail, then claim again after advancing blocks.
    """
    total = 1_000_000_000
    start = block - 100_000
    end = block + 200_000
    create_grant(
        conn,
        label=SEED_LABEL,
        beneficiary=SEED_ADDRESS,
        total=total,
        start=start,
        end=end,
    )


# ---------------------------------------------------------------------------
# Flask app
# ---------------------------------------------------------------------------


def create_app(db_path: str | None = None) -> Flask:
    path = db_path or os.environ.get("VESTING_DB", DEFAULT_DB)
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("VESTING_SECRET", "dev-only-change-me")
    init_db(path)

    def db() -> sqlite3.Connection:
        if "db" not in g:
            g.db = connect(path)
        return g.db

    @app.teardown_appcontext
    def close_db(_exc: BaseException | None) -> None:
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    @app.template_filter("units")
    def units(value: int) -> str:
        return f"{int(value):,}"

    @app.get("/")
    def index():
        conn = db()
        block = get_current_block(conn)
        summaries = address_summaries(conn, block)
        addresses = [s["address"] for s in summaries]
        focus = (request.args.get("address") or "").strip()
        if focus not in addresses:
            focus = SEED_ADDRESS if SEED_ADDRESS in addresses else (addresses[0] if addresses else "")
        focus_summary = next((s for s in summaries if s["address"] == focus), None)
        focus_lots = []
        if focus:
            for lot, claimed in list_lots(conn, owner=focus):
                unlocked = lot.unlocked(block)
                focus_lots.append(
                    {
                        "lot": lot,
                        "claimed": claimed,
                        "unlocked": unlocked,
                        "claimable": max(0, unlocked - claimed),
                        "locked": lot.size - unlocked,
                    }
                )
            focus_lots.sort(key=lambda v: (v["lot"].grant.end, v["lot"].pos_lo))
        journal = conn.execute(
            "SELECT * FROM journal ORDER BY id DESC LIMIT 40"
        ).fetchall()
        return render_template(
            "index.html",
            title=APP_TITLE,
            block=block,
            summaries=summaries,
            focus=focus,
            focus_summary=focus_summary,
            focus_lots=focus_lots,
            journal=journal,
            grants=list_grants(conn),
            max_amount=MAX_AMOUNT,
            max_advance=MAX_ADVANCE,
        )

    @app.post("/grants")
    def new_grant():
        conn = db()
        try:
            beneficiary = parse_address(request.form.get("beneficiary"), "收款地址")
            total = parse_uint(request.form.get("total"), "拨款金额（最小单位）", allow_zero=False)
            start = parse_uint(request.form.get("start_block"), "归属起始块", max_value=MAX_BLOCK)
            end = parse_uint(request.form.get("end_block"), "归属终止块", max_value=MAX_BLOCK)
            if end <= start:
                raise ValidationError("归属终止块必须大于起始块")
            label = (request.form.get("label") or "").strip()[:120]
        except ValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))
        with transaction(conn):
            grant = create_grant(
                conn,
                label=label,
                beneficiary=beneficiary,
                total=total,
                start=start,
                end=end,
            )
        flash(f"已创建拨款 #{grant.id}：{total:,} 个最小单位", "ok")
        return redirect(url_for("index", address=beneficiary))

    @app.post("/advance")
    def advance_blocks():
        conn = db()
        address = (request.form.get("address") or "").strip()
        try:
            blocks = parse_uint(request.form.get("blocks"), "推进块数", max_value=MAX_ADVANCE)
            with transaction(conn):
                new_block = advance(conn, blocks)
            flash(f"块高已推进 {blocks:,} 块，当前 {new_block:,}", "ok")
        except ValidationError as exc:
            flash(str(exc), "error")
        return redirect(url_for("index", address=address))

    @app.post("/transfer")
    def do_transfer():
        conn = db()
        address = (request.form.get("address") or "").strip()
        try:
            sender = parse_address(request.form.get("sender"), "出让地址")
            recipient = parse_address(request.form.get("recipient"), "受让地址")
            if sender == recipient:
                raise ValidationError("出让地址和受让地址不能相同")
            amount = parse_uint(request.form.get("amount"), "转让金额（最小单位）", allow_zero=False)
        except ValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index", address=address))

        try:
            with transaction(conn):
                block = get_current_block(conn)
                pieces = transfer(
                    conn, sender=sender, recipient=recipient, amount=amount, block=block
                )
        except ValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index", address=address or sender))

        detail = "、".join(
            f"{p.pos_hi - p.pos_lo:,}（份额位置 {p.pos_lo:,}–{p.pos_hi - 1:,}）"
            for p in pieces
        )
        flash(f"已从 {sender} 向 {recipient} 转让 {amount:,} 个最小单位：{detail}", "ok")
        return redirect(url_for("index", address=recipient))

    @app.post("/claim")
    def do_claim():
        conn = db()
        try:
            owner = parse_address(request.form.get("owner"), "领取地址")
        except ValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))
        try:
            with transaction(conn):
                block = get_current_block(conn)
                paid = claim(conn, owner=owner, block=block)
        except ValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index", address=owner))
        if paid:
            flash(f"{owner} 已领取 {paid:,} 个最小单位", "ok")
        else:
            flash(f"{owner} 当前没有可领取的份额（已解锁未领为 0）", "info")
        return redirect(url_for("index", address=owner))

    @app.get("/api/state")
    def api_state():
        """JSON snapshot for smoke tests and scripting."""
        conn = db()
        block = get_current_block(conn)
        accounts = {}
        for summary in address_summaries(conn, block):
            lots = []
            for lot, claimed in list_lots(conn, owner=summary["address"]):
                unlocked = lot.unlocked(block)
                lots.append(
                    {
                        "lot": lot.id,
                        "grant": lot.grant.id,
                        "pos_lo": lot.pos_lo,
                        "pos_hi": lot.pos_hi,
                        "start_block": lot.grant.start,
                        "end_block": lot.grant.end,
                        "unlocked": unlocked,
                        "claimed": claimed,
                        "claimable": max(0, unlocked - claimed),
                        "locked": lot.size - unlocked,
                    }
                )
            out = dict(summary)
            out["lots"] = lots
            accounts[summary["address"]] = out
        return {
            "block": block,
            "accounts": accounts,
            "grants": [
                {
                    "id": g.id,
                    "label": g.label,
                    "beneficiary": g.beneficiary,
                    "total": g.total,
                    "start_block": g.start,
                    "end_block": g.end,
                }
                for g in list_grants(conn)
            ],
        }

    @app.get("/healthz")
    def healthz():
        get_current_block(db())
        return {"ok": True}

    return app


if __name__ == "__main__":
    create_app().run(
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        debug=False,
    )
