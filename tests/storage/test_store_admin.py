"""move_store / store consistency check (fork issue #5).

The store is recorded twice — memories.store and the vec0 partition
key — and semantic search filters by the partition key. Moving a store
by updating only memories leaks the moved memories through search in
the old store. These tests pin the atomic move and the drift repair.
"""

from __future__ import annotations

import sqlite3
import struct

import pytest

sqlite_vec = pytest.importorskip("sqlite_vec")

from mcp_memory_service.storage.store_admin import (  # noqa: E402
    check_store_consistency,
    move_store,
    repair_store_consistency,
)

DIM = 4


def _vec(*values: float) -> bytes:
    return struct.pack(f"{DIM}f", *values)


@pytest.fixture()
def conn(tmp_path):
    connection = sqlite3.connect(tmp_path / "memory.db")
    connection.enable_load_extension(True)
    sqlite_vec.load(connection)
    connection.enable_load_extension(False)
    connection.execute(
        """
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content_hash TEXT UNIQUE NOT NULL,
            content TEXT NOT NULL,
            store TEXT DEFAULT 'default',
            deleted_at REAL DEFAULT NULL
        )
        """
    )
    connection.execute(
        f"""
        CREATE VIRTUAL TABLE memory_embeddings USING vec0(
            content_embedding FLOAT[{DIM}] distance_metric=cosine,
            store TEXT partition key
        )
        """
    )
    # A second table carrying a store column, to prove generic coverage.
    connection.execute(
        "CREATE TABLE sync_events (id INTEGER PRIMARY KEY, store TEXT)"
    )
    yield connection
    connection.close()


def _add(conn, content: str, store: str, vector: bytes) -> int:
    cursor = conn.execute(
        "INSERT INTO memories (content_hash, content, store) VALUES (?, ?, ?)",
        (f"hash-{content}", content, store),
    )
    rowid = cursor.lastrowid
    conn.execute(
        "INSERT INTO memory_embeddings (rowid, content_embedding, store) "
        "VALUES (?, ?, ?)",
        (rowid, vector, store),
    )
    conn.commit()
    return rowid


def _search_ids(conn, store: str, vector: bytes):
    rows = conn.execute(
        """
        SELECT rowid FROM memory_embeddings
        WHERE store = ? AND content_embedding MATCH ? AND k = 10
        ORDER BY distance
        """,
        (store, vector),
    ).fetchall()
    return [row[0] for row in rows]


def test_move_store_moves_memories_and_embeddings(conn):
    moved_id = _add(conn, "shared one", "default", _vec(1, 0, 0, 0))
    _add(conn, "shared two", "default", _vec(0.9, 0.1, 0, 0))
    kept_id = _add(conn, "private", "codex", _vec(0, 1, 0, 0))
    conn.execute("INSERT INTO sync_events (store) VALUES ('default')")
    conn.commit()

    result = move_store(conn, "default", "muse")

    assert result["moved"]["memories"] == 2
    assert result["moved"]["memory_embeddings"] == 2
    assert result["moved"]["sync_events"] == 1
    # Old store no longer finds them; new store does; other store untouched.
    assert _search_ids(conn, "default", _vec(1, 0, 0, 0)) == []
    assert moved_id in _search_ids(conn, "muse", _vec(1, 0, 0, 0))
    assert _search_ids(conn, "codex", _vec(0, 1, 0, 0)) == [kept_id]
    assert check_store_consistency(conn)["consistent"]


def test_move_store_empty_source_is_noop(conn):
    _add(conn, "only", "muse", _vec(1, 0, 0, 0))
    result = move_store(conn, "default", "archive")
    assert result["moved"]["memories"] == 0
    assert result["moved"]["memory_embeddings"] == 0
    assert check_store_consistency(conn)["consistent"]


def test_move_store_dry_run_changes_nothing(conn):
    _add(conn, "shared", "default", _vec(1, 0, 0, 0))
    result = move_store(conn, "default", "muse", dry_run=True)
    assert result["moved"]["memories"] == 1
    assert conn.execute(
        "SELECT store FROM memories"
    ).fetchone()[0] == "default"
    assert _search_ids(conn, "default", _vec(1, 0, 0, 0))


def test_move_store_rejects_same_and_wildcard(conn):
    with pytest.raises(ValueError):
        move_store(conn, "default", "default")
    with pytest.raises(ValueError):
        move_store(conn, "all", "muse")
    with pytest.raises(ValueError):
        move_store(conn, "default", "  ")


def test_check_and_repair_drift(conn):
    drifted_id = _add(conn, "moved by hand", "default", _vec(1, 0, 0, 0))
    _add(conn, "fine", "muse", _vec(0, 1, 0, 0))
    # Simulate the manual migration that caused the leak.
    conn.execute(
        "UPDATE memories SET store = 'muse' WHERE id = ?", (drifted_id,)
    )
    # Orphaned embedding with no memory row.
    conn.execute(
        "INSERT INTO memory_embeddings (rowid, content_embedding, store) "
        "VALUES (?, ?, ?)",
        (9999, _vec(0, 0, 1, 0), "default"),
    )
    conn.commit()

    report = check_store_consistency(conn)
    assert not report["consistent"]
    assert report["mismatched"] == [
        {"id": drifted_id, "memory_store": "muse", "embedding_store": "default"}
    ]
    assert report["orphaned"] == [{"rowid": 9999, "embedding_store": "default"}]
    # The leak: still searchable from the old store before repair.
    assert drifted_id in _search_ids(conn, "default", _vec(1, 0, 0, 0))

    fixed = repair_store_consistency(conn)
    assert fixed == {"repaired_mismatched": 1, "deleted_orphaned": 1}
    assert check_store_consistency(conn)["consistent"]
    assert _search_ids(conn, "default", _vec(1, 0, 0, 0)) == []
    assert drifted_id in _search_ids(conn, "muse", _vec(1, 0, 0, 0))
