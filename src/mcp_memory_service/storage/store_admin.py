# Copyright 2024 Heinrich Krupp
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Store administration: move memories between stores, check consistency.

A memory's store is recorded twice: ``memories.store`` and the ``store``
partition key on the ``memory_embeddings`` vec0 table. Semantic search
filters by the vec0 partition key, so updating only ``memories`` leaves
moved memories searchable from the old store — an isolation leak for
scoped deployments. The vec0 partition key does not support UPDATE, so
embedding rows have to be deleted and re-inserted under the new store.

These helpers operate on a plain sqlite3 connection (with sqlite-vec
loaded) so the CLI can use them without starting the server or loading
an embedding model.
"""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List

# Tables handled explicitly; everything else carrying a ``store`` column
# is discovered from the schema and updated generically.
_EXPLICIT_TABLES = {"memories", "memory_embeddings"}


def open_store_db(db_path: str) -> sqlite3.Connection:
    """Open the database with sqlite-vec loaded (needed for vec0 rows)."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    try:
        import sqlite_vec  # inline import: keep optional dependencies lazy

        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
    except Exception:
        conn.close()
        raise
    return conn


def _table_names(conn: sqlite3.Connection) -> List[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\'"
    ).fetchall()
    return [row[0] for row in rows]


def _has_store_column(conn: sqlite3.Connection, table: str) -> bool:
    cols = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    return any(col[1] == "store" for col in cols)


def _other_store_tables(conn: sqlite3.Connection) -> List[str]:
    """Tables (besides memories/vec0 and vec0 shadow tables) with a store column."""
    tables = []
    for name in _table_names(conn):
        if name in _EXPLICIT_TABLES or name.startswith("memory_embeddings_"):
            continue
        if _has_store_column(conn, name):
            tables.append(name)
    return tables


def _vec_has_store(conn: sqlite3.Connection) -> bool:
    if "memory_embeddings" not in _table_names(conn):
        return False
    return _has_store_column(conn, "memory_embeddings")


def _validate_store_name(name: str, label: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned:
        raise ValueError(f"{label} store name must not be empty")
    if cleaned == "all":
        raise ValueError(f"{label} store name must not be 'all' (read-scope wildcard)")
    return cleaned


def move_store(
    conn: sqlite3.Connection, from_store: str, to_store: str, dry_run: bool = False
) -> Dict[str, Any]:
    """Move every memory in ``from_store`` to ``to_store``, atomically.

    Updates ``memories.store``, deletes + re-inserts the vec0 embedding
    rows under the new partition key, and updates any other table that
    carries a ``store`` column. An empty source is a no-op; the target
    store needs no prior creation. Returns per-table moved counts.
    """
    from_store = _validate_store_name(from_store, "source")
    to_store = _validate_store_name(to_store, "target")
    if from_store == to_store:
        raise ValueError("source and target store are the same")

    vec_store = _vec_has_store(conn)
    other_tables = _other_store_tables(conn)

    counts: Dict[str, int] = {}
    conn.execute("BEGIN IMMEDIATE")
    try:
        if vec_store:
            # Partition key cannot be UPDATEd: read the vectors out first.
            embeddings = conn.execute(
                "SELECT rowid, content_embedding FROM memory_embeddings "
                "WHERE store = ?",
                (from_store,),
            ).fetchall()
        else:
            embeddings = []

        cursor = conn.execute(
            "UPDATE memories SET store = ? WHERE store = ?",
            (to_store, from_store),
        )
        counts["memories"] = cursor.rowcount

        if vec_store and embeddings:
            conn.executemany(
                "DELETE FROM memory_embeddings WHERE rowid = ?",
                [(rowid,) for rowid, _ in embeddings],
            )
            conn.executemany(
                "INSERT INTO memory_embeddings (rowid, content_embedding, store) "
                "VALUES (?, ?, ?)",
                [(rowid, blob, to_store) for rowid, blob in embeddings],
            )
        counts["memory_embeddings"] = len(embeddings)

        for table in other_tables:
            cursor = conn.execute(
                f'UPDATE "{table}" SET store = ? WHERE store = ?',
                (to_store, from_store),
            )
            if cursor.rowcount:
                counts[table] = cursor.rowcount

        if dry_run:
            conn.execute("ROLLBACK")
        else:
            conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return {
        "from_store": from_store,
        "to_store": to_store,
        "dry_run": dry_run,
        "moved": counts,
    }


def check_store_consistency(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Report drift between ``memories.store`` and the vec0 partition key.

    ``mismatched``: embedding rows whose store differs from the memory's.
    ``orphaned``: embedding rows with no matching memory.
    ``missing_embeddings``: memories with no embedding row (can be
    legitimate while embedding is pending, so it is only reported).
    """
    if not _vec_has_store(conn):
        return {
            "vec_store_partition": False,
            "mismatched": [],
            "orphaned": [],
            "missing_embeddings": 0,
            "consistent": True,
        }

    mismatched = conn.execute(
        """
        SELECT m.id, m.store, e.store
        FROM memories m
        JOIN memory_embeddings e ON e.rowid = m.id
        WHERE e.store IS NOT m.store
        ORDER BY m.id
        """
    ).fetchall()
    orphaned = conn.execute(
        """
        SELECT e.rowid, e.store
        FROM memory_embeddings e
        LEFT JOIN memories m ON m.id = e.rowid
        WHERE m.id IS NULL
        ORDER BY e.rowid
        """
    ).fetchall()
    missing = conn.execute(
        """
        SELECT COUNT(*) FROM memories m
        LEFT JOIN memory_embeddings e ON e.rowid = m.id
        WHERE e.rowid IS NULL
        """
    ).fetchone()[0]

    return {
        "vec_store_partition": True,
        "mismatched": [
            {"id": rowid, "memory_store": mem_store, "embedding_store": emb_store}
            for rowid, mem_store, emb_store in mismatched
        ],
        "orphaned": [
            {"rowid": rowid, "embedding_store": emb_store}
            for rowid, emb_store in orphaned
        ],
        "missing_embeddings": missing,
        "consistent": not mismatched and not orphaned,
    }


def repair_store_consistency(conn: sqlite3.Connection) -> Dict[str, Any]:
    """Fix drift found by :func:`check_store_consistency`.

    ``memories.store`` is the source of truth: mismatched embedding rows
    are deleted and re-inserted under the memory's store; orphaned
    embedding rows are deleted. Missing embeddings are left alone
    (re-embedding needs the model, which this layer does not load).
    """
    report = check_store_consistency(conn)
    if report["consistent"]:
        return {"repaired_mismatched": 0, "deleted_orphaned": 0}

    conn.execute("BEGIN IMMEDIATE")
    try:
        repaired = 0
        for item in report["mismatched"]:
            row = conn.execute(
                "SELECT content_embedding FROM memory_embeddings WHERE rowid = ?",
                (item["id"],),
            ).fetchone()
            if row is None:
                continue
            conn.execute(
                "DELETE FROM memory_embeddings WHERE rowid = ?", (item["id"],)
            )
            conn.execute(
                "INSERT INTO memory_embeddings (rowid, content_embedding, store) "
                "VALUES (?, ?, ?)",
                (item["id"], row[0], item["memory_store"]),
            )
            repaired += 1

        deleted = 0
        for item in report["orphaned"]:
            conn.execute(
                "DELETE FROM memory_embeddings WHERE rowid = ?", (item["rowid"],)
            )
            deleted += 1

        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise

    return {"repaired_mismatched": repaired, "deleted_orphaned": deleted}
