"""SQLite review store. WAL mode so the API and CLI can share it safely."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

STATUSES = ("pending", "approved", "edited", "rejected")
ACCEPTED = ("approved", "edited")

SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id TEXT PRIMARY KEY,
    cluster INTEGER NOT NULL,
    reason TEXT NOT NULL,
    record TEXT NOT NULL,          -- redacted record JSON
    auto_label TEXT NOT NULL,      -- judge output JSON
    status TEXT NOT NULL DEFAULT 'pending',
    final_label TEXT,              -- reviewer label JSON (approved = auto_label copy)
    note TEXT,
    reviewer TEXT,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS items_status ON items(status);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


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

    def upsert(self, item, label):
        """Insert new item, or refresh its auto label. Never clobbers a human decision."""
        rec = {k: v for k, v in item.items() if k not in ("cluster", "reason")}
        with self._conn() as c:
            c.execute(
                """INSERT INTO items (id, cluster, reason, record, auto_label, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET cluster=excluded.cluster, reason=excluded.reason,
                     record=excluded.record, auto_label=excluded.auto_label, updated_at=excluded.updated_at
                   WHERE items.status = 'pending'""",
                (item["id"], item["cluster"], item["reason"], json.dumps(rec), json.dumps(label), _now()),
            )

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

    def list(self, status=None, limit=50, offset=0):
        q, args = "SELECT * FROM items", []
        if status:
            q, args = q + " WHERE status = ?", [status]
        q += " ORDER BY cluster, id LIMIT ? OFFSET ?"
        with self._conn() as c:
            return [self._row(r) for r in c.execute(q, [*args, limit, offset])]

    def review(self, item_id, action, label=None, note=None, reviewer=None):
        """action: approve | edit | reject. Returns updated item or None if missing."""
        item = self.get(item_id)
        if item is None:
            return None
        if action == "approve":
            status, final = "approved", item["auto_label"]
        elif action == "edit":
            if not label:
                raise ValueError("edit requires a label")
            status, final = "edited", {**label, "judge": "human"}
        elif action == "reject":
            status, final = "rejected", None
        else:
            raise ValueError(f"unknown action {action!r}")
        with self._conn() as c:
            c.execute(
                "UPDATE items SET status=?, final_label=?, note=?, reviewer=?, updated_at=? WHERE id=?",
                (status, json.dumps(final) if final else None, note, reviewer, _now(), item_id),
            )
        return self.get(item_id)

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
                f"SELECT * FROM items WHERE status IN ({','.join('?' * len(ACCEPTED))}) ORDER BY id", ACCEPTED
            ).fetchall()
        return [self._row(r) for r in rows]
