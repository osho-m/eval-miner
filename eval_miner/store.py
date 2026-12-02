"""SQLite review store. WAL mode so the API, dashboard and nightly job can share it safely."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime

STATUSES = ("pending", "auto", "approved", "edited", "rejected")
ACCEPTED = ("auto", "approved", "edited")
HUMAN = ("approved", "edited", "rejected")

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    category TEXT NOT NULL DEFAULT 'unknown',
    difficulty TEXT NOT NULL DEFAULT 'simple',
    record TEXT NOT NULL,          -- redacted, annotated record JSON
    auto_label TEXT NOT NULL,      -- labels.build output JSON (incl. confidence and votes)
    confidence REAL NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    final_label TEXT,              -- accepted label JSON
    note TEXT,
    reviewer TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS items_status ON items(status);
CREATE TABLE IF NOT EXISTS reviews (  -- every human decision, for throughput and inter-annotator agreement
    item_id TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    action TEXT NOT NULL,
    pass INTEGER,                  -- reviewer's pass/fail verdict (NULL for reject)
    auto_pass INTEGER NOT NULL,    -- what the auto label said
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_item ON reviews(item_id);
"""


def _now():
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path):
        self.path = str(path)
        with self._conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def upsert(self, rec, label, now=None):
        """Insert, or refresh the auto label of an item no human has touched. Auto-routed items are accepted."""
        now = now or _now()
        status = "auto" if label.get("route") == "auto" else "pending"
        final = json.dumps(label) if status == "auto" else None
        with self._conn() as c:
            c.execute(
                """INSERT INTO items (id, category, difficulty, record, auto_label, confidence, status, final_label,
                                      reviewer, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET category=excluded.category, difficulty=excluded.difficulty,
                     record=excluded.record, auto_label=excluded.auto_label, confidence=excluded.confidence,
                     status=excluded.status, final_label=excluded.final_label, updated_at=excluded.updated_at
                   WHERE items.status IN ('pending', 'auto')""",
                (
                    rec["id"],
                    label.get("category", "unknown"),
                    label.get("difficulty", "simple"),
                    json.dumps(rec),
                    json.dumps(label),
                    label.get("confidence", 0.0),
                    status,
                    final,
                    "auto" if status == "auto" else None,
                    now,
                    now,
                ),
            )
        return status

    @staticmethod
    def _row(r):
        d = dict(r)
        for k in ("record", "auto_label", "final_label"):
            d[k] = json.loads(d[k]) if d[k] else None
        return d

    def get(self, item_id):
        with self._conn() as c:
            r = c.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
        return self._row(r) if r else None

    def ids(self):
        with self._conn() as c:
            return {r[0] for r in c.execute("SELECT id FROM items")}

    def list(self, status=None, limit=50, offset=0, category=None, difficulty=None, order="cluster"):
        q, args = "SELECT * FROM items WHERE 1=1", []
        for col, val in (("status", status), ("category", category), ("difficulty", difficulty)):
            if val:
                q += f" AND {col} = ?"
                args.append(val)
        # The review queue shows the least certain items first.
        q += " ORDER BY confidence, id" if order == "confidence" else " ORDER BY category, id"
        q += " LIMIT ? OFFSET ?"
        with self._conn() as c:
            return [self._row(r) for r in c.execute(q, [*args, limit, offset])]

    def review(self, item_id, action, label=None, note=None, reviewer=None):
        """action: approve | edit | reject. Returns updated item or None if missing."""
        item = self.get(item_id)
        if item is None:
            return None
        auto = item["auto_label"]
        if action == "approve":
            status, final = "approved", {**auto, "route": "human"}
        elif action == "edit":
            if not label:
                raise ValueError("edit requires a label")
            status, final = "edited", {**auto, **label, "judge": "human", "route": "human"}
        elif action == "reject":
            status, final = "rejected", None
        else:
            raise ValueError(f"unknown action {action!r}")
        reviewer = reviewer or "anonymous"
        now = _now()
        with self._conn() as c:
            c.execute(
                "UPDATE items SET status=?, final_label=?, note=?, reviewer=?, updated_at=? WHERE id=?",
                (status, json.dumps(final) if final else None, note, reviewer, now, item_id),
            )
            c.execute(
                "INSERT INTO reviews (item_id, reviewer, action, pass, auto_pass, at) VALUES (?, ?, ?, ?, ?, ?)",
                (item_id, reviewer, action, None if final is None else int(final["pass"]), int(auto["pass"]), now),
            )
        return self.get(item_id)

    def apply_feedback(self, item_id, values):
        """Fold late user feedback into a stored record. Returns the item if it is still machine-owned
        (pending/auto) and should be re-labeled, else None (unknown id, or a human already decided)."""
        item = self.get(item_id)
        if item is None:
            return None
        rec = item["record"]
        if "down" in values:
            rec["feedback"] = "down"
        elif "up" in values and rec.get("feedback") is None:
            rec["feedback"] = "up"
        rec["edited"] = bool(rec.get("edited")) or "edited" in values
        for flag, on in (("thumbs_down", rec.get("feedback") == "down"), ("edited", rec["edited"])):
            if on and flag not in rec.setdefault("flags", []):
                rec["flags"].append(flag)
        with self._conn() as c:
            c.execute("UPDATE items SET record=?, updated_at=? WHERE id=?", (json.dumps(rec), _now(), item_id))
        return {**item, "record": rec} if item["status"] in ("pending", "auto") else None

    def annotate(self, item_id, note):
        with self._conn() as c:
            c.execute("UPDATE items SET note=?, updated_at=? WHERE id=?", (note, _now(), item_id))

    def stats(self):
        with self._conn() as c:
            rows = c.execute("SELECT status, COUNT(*) n FROM items GROUP BY status").fetchall()
        out = {s: 0 for s in STATUSES}
        out.update({r["status"]: r["n"] for r in rows})
        out["total"] = sum(out[s] for s in STATUSES)
        return out

    def accepted(self):
        with self._conn() as c:
            rows = c.execute(
                f"SELECT * FROM items WHERE status IN ({','.join('?' * len(ACCEPTED))}) ORDER BY id",  # noqa: S608 (placeholders only)
                ACCEPTED,
            ).fetchall()
        return [self._row(r) for r in rows]

    def review_metrics(self):
        """Reviewer throughput, human-vs-auto agreement, and pairwise inter-annotator agreement."""
        with self._conn() as c:
            rows = [dict(r) for r in c.execute("SELECT * FROM reviews ORDER BY at")]
        by_reviewer, by_item = {}, {}
        for r in rows:
            by_reviewer[r["reviewer"]] = by_reviewer.get(r["reviewer"], 0) + 1
            if r["pass"] is not None:
                by_item.setdefault(r["item_id"], {})[r["reviewer"]] = r["pass"]
        verdicts = [r for r in rows if r["pass"] is not None]
        pairs = agree = 0
        for votes in by_item.values():
            v = list(votes.values())
            for i in range(len(v)):
                for k in range(i + 1, len(v)):
                    pairs += 1
                    agree += v[i] == v[k]
        return {
            "reviews": len(rows),
            "by_reviewer": by_reviewer,
            "human_auto_agreement": round(sum(r["pass"] == r["auto_pass"] for r in verdicts) / len(verdicts), 4) if verdicts else None,
            "inter_annotator_pairs": pairs,
            "inter_annotator_agreement": round(agree / pairs, 4) if pairs else None,
        }
