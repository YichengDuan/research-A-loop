"""SQLite (WAL) persistence for runtime state.

Every process opens its own connection. Multi-statement invariants (GPU reservation,
idempotent submit, message dedup) use ``BEGIN IMMEDIATE`` so they are serialized across
processes by SQLite's write lock.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from importlib import resources
from pathlib import Path
from typing import Any, Iterator


def _migrations() -> list[tuple[int, str]]:
    out = []
    for entry in resources.files("researchloop.storage.migrations").iterdir():
        name = entry.name
        if name.endswith(".sql"):
            out.append((int(name.split("_", 1)[0]), entry.read_text()))
    return sorted(out)


def dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def loads(s: str | None) -> Any:
    return None if s is None else json.loads(s)


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=30)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA busy_timeout=30000")
        # switching a new database to WAL can fail with "locked" without waiting on the busy handler
        # when another process opens it at the same moment: retry
        deadline = time.time() + 30
        while True:
            try:
                self.conn.execute("PRAGMA journal_mode=WAL")
                break
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or time.time() > deadline:
                    raise
                time.sleep(0.05)
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._migrate()

    def close(self) -> None:
        self.conn.close()

    # ------------------------------------------------------------------ infra
    def _migrate(self) -> None:
        for version, sql in _migrations():
            with self.tx():
                # read the version inside the write lock: another process may have just migrated
                if self.conn.execute("PRAGMA user_version").fetchone()[0] >= version:
                    continue
                for stmt in _split_sql(sql):
                    self.conn.execute(stmt)
                self.conn.execute(f"PRAGMA user_version={version}")

    @property
    def schema_version(self) -> int:
        return self.conn.execute("PRAGMA user_version").fetchone()[0]

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """Serializable write transaction (BEGIN IMMEDIATE)."""
        if self.conn.in_transaction:
            yield self.conn  # nested: join outer transaction
            return
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    def one(self, sql: str, *args: Any) -> sqlite3.Row | None:
        return self.conn.execute(sql, args).fetchone()

    def all(self, sql: str, *args: Any) -> list[sqlite3.Row]:
        return self.conn.execute(sql, args).fetchall()

    def execute(self, sql: str, *args: Any) -> sqlite3.Cursor:
        return self.conn.execute(sql, args)

    def update(self, table: str, key_col: str, key: Any, **fields: Any) -> None:
        if not fields:
            return
        if table in ("runs", "iterations"):
            fields.setdefault("updated_at", time.time())
        cols = ", ".join(f"{k}=?" for k in fields)
        self.conn.execute(f"UPDATE {table} SET {cols} WHERE {key_col}=?", (*fields.values(), key))

    # ------------------------------------------------------------------ events
    def event(self, type_: str, run_id: str | None = None, iteration_id: str | None = None, **payload: Any) -> None:
        self.conn.execute(
            "INSERT INTO events(ts, run_id, iteration_id, type, payload_json) VALUES (?,?,?,?,?)",
            (time.time(), run_id, iteration_id, type_, dumps(payload)),
        )

    def events(self, run_id: str, since_id: int = 0, limit: int = 1000) -> list[sqlite3.Row]:
        return self.all(
            "SELECT * FROM events WHERE run_id=? AND id>? ORDER BY id LIMIT ?", run_id, since_id, limit
        )

    # ------------------------------------------------------------------ message dedup
    def message_processed(self, source: str, message_id: str) -> bool:
        return self.one(
            "SELECT 1 FROM processed_messages WHERE source=? AND message_id=?", source, message_id
        ) is not None

    def mark_message_processed(self, source: str, message_id: str, task_id: str | None = None) -> bool:
        """Returns False if it was already processed (duplicate delivery)."""
        cur = self.conn.execute(
            "INSERT OR IGNORE INTO processed_messages(source, message_id, task_id, processed_at) VALUES (?,?,?,?)",
            (source, message_id, task_id, time.time()),
        )
        return cur.rowcount == 1


def _split_sql(sql: str) -> list[str]:
    # migrations contain no semicolons inside literals/triggers; keep it simple
    lines = [ln for ln in sql.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]
