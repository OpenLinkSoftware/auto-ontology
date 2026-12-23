# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Virtuoso store's parts that need no server, and the backend switch."""

from __future__ import annotations

import struct

import pytest

from auto_ontology import vdb
from auto_ontology.vdb import virtuoso
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.virtuoso import VirtuosoVDB, connection_string_from_env


def _store(**kwargs: object) -> VirtuosoVDB:
    return VirtuosoVDB(connection_string="DSN=x", vector_size=2, **kwargs)


def _record(node_id: object, embedding: list[float], text: str = "t") -> dict:
    return {"text": text, "metadata": {"id": node_id, "embedding": embedding}}


def test_vectors_are_packed_as_the_server_reads_them() -> None:
    assert virtuoso._pack_vector([1.0, 0.0]) == b"\xca\xbc\x02" + struct.pack(
        ">2f", 1.0, 0.0
    )
    packed = virtuoso._pack_vector([0.5] * 2048)
    assert packed[:6] == b"\xca\xbd" + struct.pack(">i", 2048)
    assert len(packed) == 6 + 4 * 2048


def test_text_is_packed_as_utf8_with_its_byte_length() -> None:
    assert virtuoso._pack_text(None) == b"\xcc"
    assert virtuoso._pack_text("é") == b"\xb5\x02\xc3\xa9"
    assert virtuoso._pack_text("a" * 256)[:5] == b"\xb6" + struct.pack(">i", 256)


def test_a_long_vector_is_split_into_short_parameters() -> None:
    expression, parts = virtuoso._vector_parameter([0.5] * 2048)
    assert expression.count("?") == len(parts) > 1
    assert max(map(len, parts)) <= virtuoso._PARAM_BYTES
    assert b"".join(parts) == virtuoso._pack_vector([0.5] * 2048)


def test_ids_match_by_their_json_text() -> None:
    assert virtuoso._key("5") == virtuoso._key(5)
    assert virtuoso._key("true") == virtuoso._key(True)
    assert virtuoso._key("a") != virtuoso._key("A")
    assert virtuoso._key(None) is None


def test_blocks_respect_the_row_and_byte_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, _, _ = virtuoso._build_copy_rows(
        [_record(str(i), [1.0, 0.0]) for i in range(5)], upsert=True
    )
    assert len(list(VirtuosoVDB._blocks(rows, 2))) == 3
    monkeypatch.setattr(virtuoso, "_MAX_STAGE_BYTES", 300)
    assert len(list(VirtuosoVDB._blocks(rows, 500))) > 1
    monkeypatch.setattr(virtuoso, "_MAX_STAGE_BYTES", 10)
    with pytest.raises(ValueError, match="record id '0' is too large"):
        list(VirtuosoVDB._blocks(rows, 500))


def test_a_wrong_width_is_refused_before_anything_is_sent() -> None:
    with pytest.raises(ValueError, match="expected 2 dimensions, not 3"):
        _store().write_to_index([_record("a", [1.0, 2.0, 3.0])])


def test_where_uses_columns_and_falls_back_to_the_metadata() -> None:
    condition, params = VirtuosoVDB._where({"label": ["A", "B"], "database_name": "d"})
    assert condition == '"label" IN (?, ?) AND "database_name" IN (?)'
    assert params == ["A", "B", "d"]
    condition, params = VirtuosoVDB._where({"schema_name": 'a"é'})
    assert "langchain_metadata" in condition
    assert params == ['"schema_name": "a\\"\\u00e9"']
    assert VirtuosoVDB._where({"label": []})[0] == "1 = 0"
    assert VirtuosoVDB._where({}) == ("", [])


class _IndexCursor:
    """Answers the three statements of an indexed search."""

    def __init__(self, candidates: list[tuple], queued: int = 0) -> None:
        self.candidates, self.queued, self.sql = candidates, queued, []

    def execute(self, sql: str, *_: object) -> None:
        self.sql.append(sql)

    def fetchone(self) -> tuple[int]:
        return (self.queued,)

    def fetchall(self) -> list[tuple]:
        if "VECTOR_DISTANCE" in self.sql[-1]:
            return self.candidates
        return [(r, b"t%d" % r, b"{}", d, lab) for r, d, lab, _ in self.candidates]


def _indexed_store() -> VirtuosoVDB:
    store = _store()
    store._owner, store._indexed = "me", True
    return store


def test_an_indexed_search_filters_its_candidates_itself() -> None:
    # The driver ends a short value in NUL, and gives distances as text.
    rows = [(1, "a\x00", "L", "0.3"), (2, "b", "L", "0.1"), (3, "a", "L", "0.2")]
    cur = _IndexCursor(rows)
    hits = _indexed_store()._from_index(cur, [1.0, 0.0], {"database_name": "a"}, 2)
    assert [hit["text"] for hit in hits] == ["t3", "t1"]
    assert hits[1]["metadata"]["database_name"] == "a"
    assert "select top 200 " in cur.sql[1]


def test_a_scan_decides_when_the_index_cannot() -> None:
    store, row = _indexed_store(), (1, "a", "L", "0.1")
    search = {"cur": _IndexCursor([row]), "query": [1.0, 0.0], "where": {}, "top_k": 1}
    assert len(store._from_index(**search)) == 1
    too_few = {**search, "top_k": 2}
    queued = {**search, "cur": _IndexCursor([row], queued=1)}
    metadata = {**search, "where": {"schema_name": "s"}}
    for other in (too_few, queued, metadata):
        assert store._from_index(**other) == []
    store._indexed = False
    assert store._from_index(**search) == []


@pytest.mark.parametrize("where", [{"$or": []}, {"label": {"$ne": "A"}}])
def test_where_refuses_operators(where: dict) -> None:
    with pytest.raises(ValueError, match="unsupported vector filter"):
        VirtuosoVDB._where(where)


def test_search_within_refuses_a_field_without_a_column() -> None:
    with pytest.raises(ValueError, match="'other'"):
        _store().retrieval_within(
            [1.0, 0.0], {("d", "v")}, field="other", label="L", top_k=1
        )


def test_connection_string_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("CONNECTION", "USER", "PASSWORD"):
        monkeypatch.delenv(f"VIRTUOSO_VDB_{name}", raising=False)
    with pytest.raises(ValueError, match="VIRTUOSO_VDB_CONNECTION"):
        connection_string_from_env()
    monkeypatch.setenv("VIRTUOSO_VDB_CONNECTION", "DSN=v;")
    assert connection_string_from_env() == "DSN=v"
    monkeypatch.setenv("VIRTUOSO_VDB_USER", "u")
    monkeypatch.setenv("VIRTUOSO_VDB_PASSWORD", "p{}")
    assert connection_string_from_env() == "DSN=v;UID=u;PWD=p{}"
    monkeypatch.setenv("VIRTUOSO_VDB_PASSWORD", "p;HOST=elsewhere")
    with pytest.raises(ValueError, match="VIRTUOSO_VDB_PASSWORD cannot contain"):
        connection_string_from_env()


def test_the_backend_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p")
    monkeypatch.setenv("VIRTUOSO_VDB_CONNECTION", "DSN=v")
    monkeypatch.delenv("VIRTUOSO_VDB_CATALOG", raising=False)
    monkeypatch.delenv("VDB_BACKEND", raising=False)
    assert isinstance(vdb.get_vdb(), PostgresVDB)
    monkeypatch.setenv("VDB_BACKEND", "Virtuoso")
    store = vdb.get_vdb(collection_name="c")
    assert isinstance(store, VirtuosoVDB)
    assert (store.collection_name, store.catalog) == ("c", "AUTO_ONTOLOGY")
    monkeypatch.setenv("VDB_BACKEND", "mongo")
    with pytest.raises(ValueError, match="VDB_BACKEND must be"):
        vdb.get_vdb()


class _Conn:
    def __init__(self, alive: bool = True) -> None:
        self.alive, self.log = alive, []

    def cursor(self) -> "_Conn":
        return self

    def execute(self, _: str) -> "_Conn":
        if not self.alive:
            raise RuntimeError("link failure")
        return self

    def fetchone(self) -> tuple[int]:
        return (1,)

    def commit(self) -> None:
        self.log.append("commit")

    def rollback(self) -> None:
        self.log.append("rollback")

    def close(self) -> None:
        self.log.append("close")


def test_the_pool_reuses_good_connections_and_drops_failed_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[_Conn] = []

    class _Driver:
        @staticmethod
        def connect(*_: object, **__: object) -> _Conn:
            opened.append(_Conn())
            return opened[-1]

    monkeypatch.setattr(virtuoso, "_pyodbc", lambda: _Driver)
    pool = virtuoso._Pool()
    for _ in range(2):
        with pool.connection("a"):
            pass
    assert len(opened) == 1 and opened[0].log.count("commit") == 2
    with pytest.raises(KeyError):
        with pool.connection("a"):
            raise KeyError
    assert "rollback" in opened[0].log
    with pool.connection("a"):
        pass
    assert len(opened) == 2
    # Idle for long enough to be checked, and found dead.
    monkeypatch.setattr(virtuoso, "_IDLE_CHECK_S", -1.0)
    opened[1].alive = False
    with pool.connection("a") as conn:
        assert conn is opened[2]
