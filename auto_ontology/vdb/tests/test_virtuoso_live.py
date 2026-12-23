# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Virtuoso store against a server.

Runs only with ``VIRTUOSO_VDB_TEST=1`` and the ``VIRTUOSO_VDB_*`` connection
variables set. It creates one collection in ``VIRTUOSO_VDB_CATALOG`` and drops
it. The server's precomputed-vector setting may be on or off: with it off the
collection has no index and every search is exact.
"""

from __future__ import annotations

import contextlib
import os
import random
import uuid
from collections.abc import Iterator

import pytest

from auto_ontology.vdb import virtuoso
from auto_ontology.vdb.postgres import placement_row_id
from auto_ontology.vdb.virtuoso import VirtuosoVDB, connection_string_from_env

pytestmark = pytest.mark.skipif(
    os.environ.get("VIRTUOSO_VDB_TEST") != "1", reason="VIRTUOSO_VDB_TEST is not 1"
)

_WIDTH = 2048
_random = random.Random(11)


def _vector() -> list[float]:
    return [_random.gauss(0, 1) for _ in range(_WIDTH)]


def _record(
    node_id: object, vector: list[float], text: str = "text", **metadata: object
) -> dict:
    metadata = {"label": "L", **metadata, "id": node_id, "embedding": vector}
    return {"document_type": "test", "text": text, "metadata": metadata}


@pytest.fixture(scope="module")
def store() -> Iterator[VirtuosoVDB]:
    made = VirtuosoVDB(
        connection_string=connection_string_from_env(),
        collection_name=f"t_{uuid.uuid4().hex[:8]}",
        catalog=os.environ.get("VIRTUOSO_VDB_CATALOG", "AOTEST"),
        vector_size=_WIDTH,
    )
    try:
        yield made
    finally:
        with made._cursor() as cur:
            drops = [
                # Or the rows queued for the index outlive it.
                "DB.DBA.VEC_SQL_WORKER_TICK(1000)",
                f"drop index {virtuoso._ident(made._index_name)} {made._name()}",
                f"drop table {made._name()}",
                f"drop table {made._name('__stage')}",
                f"drop procedure {made._name('__load')}",
            ]
            for statement in drops:
                with contextlib.suppress(Exception):
                    cur.execute(statement)
        virtuoso.close_connections()


@pytest.fixture
def db() -> str:
    return f"db_{uuid.uuid4().hex[:8]}"


def _near(store: VirtuosoVDB, vector: list[float], db: str, k: int = 1) -> list[dict]:
    return store.retrieval([vector], top_k=k, where={"database_name": db})[0]


def _ids(hits: list[dict]) -> list[object]:
    return [hit["metadata"]["id"] for hit in hits]


def test_a_row_is_found_as_soon_as_it_is_written(store: VirtuosoVDB, db: str) -> None:
    vector = _vector()
    text = "naïve 日本 😀 " + "xé" * 20_000
    note = "日" * 5_000
    record = _record("n'1\"é", vector, text, database_name=db, name="ñ", note=note)
    assert store.run([record]) == 1
    (hit,) = _near(store, vector, db)
    assert hit["text"] == text
    assert hit["metadata"] == {
        "document_type": "test",
        "id": "n'1\"é",
        "name": "ñ",
        "note": note,
        "label": "L",
        "database_name": db,
    }
    assert hit["_distance"] == pytest.approx(0, abs=1e-5)


def test_an_upsert_replaces_the_row(store: VirtuosoVDB, db: str) -> None:
    old, new = _vector(), _vector()
    store.run([_record(f"{db}-u", old, "old", database_name=db)], upsert=True)
    store.run([_record(f"{db}-u", new, "new", database_name=db)], upsert=True)
    (hit,) = _near(store, new, db, k=5)
    assert hit["text"] == "new" and hit["_distance"] < 1e-5


def test_filters_and_order_match_an_exact_search(store: VirtuosoVDB, db: str) -> None:
    rows = [
        _record(
            f"{db}-{i}",
            _vector(),
            database_name=db,
            label="AB"[i % 2],
            schema_name=f"s{i % 3}",
        )
        for i in range(30)
    ]
    assert store.run(rows) == 30
    query = _vector()

    def cosine(row: dict) -> float:
        v = row["metadata"]["embedding"]
        dot = sum(a * b for a, b in zip(v, query))
        size = sum(a * a for a in v) ** 0.5 * sum(b * b for b in query) ** 0.5
        return 1 - dot / size

    def expected(**where: str) -> list[str]:
        kept = [r for r in rows if all(r["metadata"][k] == v for k, v in where.items())]
        return [r["metadata"]["id"] for r in sorted(kept, key=cosine)][:10]

    for where in ({}, {"label": "A"}, {"schema_name": "s1"}):
        scope = {"database_name": db, **where}
        hits = store.retrieval([query], top_k=10, where=scope)[0]
        assert _ids(hits) == expected(**where)
    both = store.retrieval(
        [query, query], top_k=3, where={"database_name": db, "label": ["A", "B"]}
    )
    assert [_ids(hits) for hits in both] == [expected()[:3]] * 2


def test_search_within_conversations(store: VirtuosoVDB, db: str) -> None:
    vector = _vector()
    store.run(
        [
            _record(f"{db}-{c}", vector, c, database_name=db, conversation_id=c)
            for c in ("c1", "c2", "c3")
        ]
    )

    def within(*pairs: tuple[str, str], label: str = "L") -> set[str]:
        hits = store.retrieval_within(
            vector, set(pairs), field="conversation_id", label=label, top_k=5
        )
        return {hit["text"] for hit in hits}

    assert within((db, "c1"), (db, "c3")) == {"c1", "c3"}
    assert within(("other", "c1")) == within((db, "c1"), label="M") == set()
    assert store.delete_by_conversation(db, "c1", keep_ids=[f"{db}-c1"]) == 0
    assert store.delete_by_conversation(db, "c1", keep_ids=["x"]) == 1
    assert store.delete_by_conversation(db, "c2") == 1
    assert _ids(_near(store, vector, db, k=5)) == [f"{db}-c3"]


def test_reads_by_id(store: VirtuosoVDB, db: str) -> None:
    store.run(
        [
            _record(f"{db}-a", _vector(), "50%_off", database_name=db, embed_model="m"),
            _record(7, _vector(), "plain", database_name=db),
        ]
    )
    rows = store.fetch_rows_for_diff(db, ["L"])
    assert rows[f"{db}-a"][0][:2] == ("50%_off", "m")
    assert rows["7"][0][:2] == ("plain", None)
    assert store.fetch_rows_for_diff(db, ["M"]) == {}
    ids = [f"{db}-a", "7", "missing"]
    assert store.ids_with_content_containing(ids, "%_") == [f"{db}-a"]
    assert (f"{db}-a", db) in store.stored_placements(ids)
    assert store.delete_by_ids(ids) == 2


def test_placements(store: VirtuosoVDB, db: str) -> None:
    node, other = f"{db}-p", f"{db}2"
    store.run([_record(node, _vector(), database_name=db)])
    store.run(
        [_record(node, _vector(), database_name=d) for d in (db, other)],
        by_placement=True,
    )
    assert store.stored_placements([node]) == {(node, db), (node, other)}
    # The appended row goes; the placement's own stays.
    assert store.delete_placements([(node, db)], keep_placement_rows=True) == 1
    ((_, _, row_id),) = store.fetch_rows_for_diff(db, ["L"])[node]
    assert row_id == placement_row_id(node, db)
    assert store.delete_placements([(node, db)]) == 1
    assert store.stored_placements([node]) == {(node, other)}
    assert store.delete_by_id(node) == 1


def test_superseded_rows(store: VirtuosoVDB, db: str) -> None:
    node = f"{db}-s"
    store.run([_record(node, _vector(), "old", database_name=db)])
    old = {
        k: [r[2] for r in v] for k, v in store.fetch_rows_for_diff(db, ["L"]).items()
    }
    store.run([_record(node, _vector(), "new", database_name=db)], upsert=True)
    assert store.delete_superseded(old) == 1
    assert [r[0] for r in store.fetch_rows_for_diff(db, ["L"])[node]] == ["new"]
    assert len(store.delete_by_database(db)) == 1
    assert store.delete_by_database(db) == []


def test_a_failed_write_leaves_nothing(
    store: VirtuosoVDB, db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks = store._blocks

    def broken(rows: list, batch_size: int) -> Iterator[bytes]:
        yield from blocks(rows, batch_size)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(store, "_blocks", broken)
    with pytest.raises(RuntimeError, match="interrupted"):
        store.run([_record(f"{db}-f", _vector(), database_name=db)])
    assert store.fetch_rows_for_diff(db, ["L"]) == {}


def test_another_width_is_refused(store: VirtuosoVDB) -> None:
    other = VirtuosoVDB(
        connection_string=store.connection_string,
        collection_name=store.collection_name,
        catalog=store.catalog,
        vector_size=16,
    )
    with pytest.raises(ValueError, match=f"holds {_WIDTH}-wide"):
        other.create_index()
