# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Vector store backed by Virtuoso's SQL vector index, over ODBC.

Same contract as :class:`~auto_ontology.vdb.postgres.PostgresVDB`; selected
with ``VDB_BACKEND=virtuoso``. Three things differ from pgvector:

* **Writes are staged.** One row per ODBC call costs a round trip each, and a
  2048-wide vector is too long for an ordinary parameter. Rows are packed in
  Virtuoso's own serialization, sent as one LONG VARBINARY value, and unpacked
  by a stored procedure.
* **New vectors are indexed by a queue.** Virtuoso's scheduler works through it
  every few minutes, and until then a row has no distance. A write therefore
  runs the worker itself, after it commits.
* **The index needs an integer key**, so the row id is a second, unique column.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import logging
import os
import struct
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from typing import Any

from auto_ontology.vdb.postgres import (
    _DATABASE_METADATA_COLUMN,
    _LABEL_METADATA_COLUMN,
    _PROMOTED_METADATA_LENGTH,
    _build_copy_rows,
    _dedupe_copy_rows,
    _embed_dimensions,
    _row_id,
    placement_row_id,
)

logger = logging.getLogger(__name__)

#: A staged value is read back with ``blob_to_string``, which stops at 10 MB.
_MAX_STAGE_BYTES = 8_000_000
#: The driver sends a longer parameter as a blob, which only INSERT accepts.
_PARAM_BYTES = 1900
#: Hashes per ``IN`` list.
_IN_BATCH = 500
#: How long a write waits for its vectors to be indexed before it leaves the
#: rest to the server's scheduler.
_INDEX_TIMEOUT_S = 120.0
_INDEX_TICK = 1000
#: An idle connection older than this is checked before it is used again.
_IDLE_CHECK_S = 30.0

#: Rows asked of the index per hit wanted, and at least. A filter applies to
#: what the index returns, so it needs some to choose from; and without one,
#: ``top 10`` over real text found as few as 1 of the 10 nearest rows, where
#: ``top 200`` found all of them.
_CANDIDATES_PER_HIT = 20
_MIN_CANDIDATES = 200
#: What a second, wider search asks for when the first leaves too few.
_MAX_CANDIDATES = 10_000
#: The most rows a search measures one by one. A scan of millions has made a
#: whole server stop answering, and it outlives the client that asked for it.
_MAX_SCAN_ROWS = 20_000
_SEARCH_TIMEOUT_S = 30

_CONVERSATION_FIELD = "conversation_id"


# ----------------------------------------------------------------------
# Virtuoso's serialization, as read by its ``deserialize()``
# ----------------------------------------------------------------------


def _header(tag: int, count: int) -> bytes:
    if count < 128:
        return bytes([tag, 0xBC, count])
    return bytes([tag, 0xBD]) + struct.pack(">i", count)


def _pack_text(value: str | None) -> bytes:
    if value is None:
        return b"\xcc"
    data = value.encode("utf-8")
    if len(data) < 256:
        return b"\xb5" + bytes([len(data)]) + data
    return b"\xb6" + struct.pack(">i", len(data)) + data


def _pack_vector(values: Iterable[float]) -> bytes:
    floats = [float(value) for value in values]
    return _header(0xCA, len(floats)) + struct.pack(f">{len(floats)}f", *floats)


def _pack_array(items: list[bytes]) -> bytes:
    return _header(0xC1, len(items)) + b"".join(items)


def _vector_parameter(values: Iterable[float]) -> tuple[str, list[bytes]]:
    """The SQL expression and parameters that rebuild a vector on the server."""
    data = _pack_vector(values)
    parts = [data[i : i + _PARAM_BYTES] for i in range(0, len(data), _PARAM_BYTES)]
    casts = ", ".join(["cast(? as varbinary)"] * len(parts))
    joined = f"concat({casts})" if len(parts) > 1 else casts
    return f"deserialize({joined})", parts


# ----------------------------------------------------------------------
# Values
# ----------------------------------------------------------------------


def _json_text(value: Any) -> str | None:
    """*value* as Postgres' ``->>`` reads it from JSON: strings bare."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, default=str)


def _key(value: Any) -> str | None:
    """A fixed-size key for matching an id of any length or script exactly."""
    text = _json_text(value)
    return None if text is None else hashlib.sha1(text.encode()).hexdigest()


def _read_text(value: str | None) -> str | None:
    """A character value from the driver, which ends short NVARCHARs in NUL.

    No stored value holds a NUL: the write path refuses them.
    """
    return None if value is None else value.rstrip("\x00")


def _read_long(value: bytes | str | None) -> str:
    """A LONG VARBINARY of UTF-8, which is how the store keeps text.

    Not LONG NVARCHAR: the driver garbles one past its first thousand or so
    characters.
    """
    if isinstance(value, str):
        return value
    return bytes(value or b"").decode("utf-8")


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _values(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple, set)) else [value]


def _batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _in_hashes(column: str, keys: Iterable[str]) -> str:
    """``column IN (...)`` over hex digests or uuids, which need no quoting."""
    return f"{_ident(column)} IN ({', '.join(repr(key) for key in keys)})"


# ----------------------------------------------------------------------
# Connections
# ----------------------------------------------------------------------


def _pyodbc() -> Any:
    from auto_ontology.connectors.odbc import _import_pyodbc

    return _import_pyodbc()


def connection_string_from_env() -> str:
    """The ODBC connection string from the ``VIRTUOSO_VDB_*`` variables."""
    base = os.environ.get("VIRTUOSO_VDB_CONNECTION", "").strip().rstrip(";")
    if not base:
        raise ValueError(
            "VDB_BACKEND=virtuoso needs VIRTUOSO_VDB_CONNECTION, an ODBC "
            "connection string such as 'DSN=Virtuoso'"
        )
    parts = [base]
    for keyword, name in (
        ("UID", "VIRTUOSO_VDB_USER"),
        ("PWD", "VIRTUOSO_VDB_PASSWORD"),
    ):
        value = os.environ.get(name, "")
        if ";" in value:
            # The driver has no quoting for it: it takes {} literally.
            raise ValueError(f"{name} cannot contain ';'")
        if value:
            parts.append(f"{keyword}={value}")
    return ";".join(parts)


class _Pool:
    """Idle connections by connection string. A forked child starts empty."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pid = os.getpid()
        self._idle: dict[str, list[tuple[Any, float]]] = {}

    def _take(self, connection_string: str) -> tuple[Any, float] | None:
        with self._lock:
            if self._pid != os.getpid():
                self._pid, self._idle = os.getpid(), {}
            idle = self._idle.get(connection_string)
            return idle.pop() if idle else None

    @contextlib.contextmanager
    def connection(self, connection_string: str) -> Iterator[Any]:
        """A connection in a transaction: committed on success, else dropped."""
        conn = None
        while (taken := self._take(connection_string)) is not None:
            conn, since = taken
            if time.monotonic() - since < _IDLE_CHECK_S or _alive(conn):
                break
            conn = None
        if conn is None:
            conn = _pyodbc().connect(connection_string, autocommit=False, timeout=15)
        try:
            yield conn
            conn.commit()
        except BaseException:
            # Not returned to the pool: whatever failed may be the connection.
            with contextlib.suppress(Exception):
                conn.rollback()
            with contextlib.suppress(Exception):
                conn.close()
            raise
        with self._lock:
            self._idle.setdefault(connection_string, []).append(
                (conn, time.monotonic())
            )

    def close(self) -> None:
        with self._lock:
            idle, self._idle = self._idle, {}
        for connections in idle.values():
            for conn, _ in connections:
                with contextlib.suppress(Exception):
                    conn.close()


def _alive(conn: Any) -> bool:
    try:
        cur = conn.cursor()
        cur.execute("select 1").fetchone()
        cur.close()
        return True
    except Exception:  # noqa: BLE001 - any failure means: open another
        with contextlib.suppress(Exception):
            conn.close()
        return False


_pool = _Pool()
_setup_lock = threading.Lock()


def close_connections() -> None:
    """Close the process's idle connections."""
    _pool.close()


atexit.register(close_connections)


class VirtuosoVDB:
    """One collection as a Virtuoso table with an HNSW cosine index."""

    metadata_filter_format = "dict"

    def __init__(
        self,
        *,
        connection_string: str,
        collection_name: str = "data_objects_layer",
        catalog: str = "AUTO_ONTOLOGY",
        vector_size: int | None = None,
        **_: Any,
    ) -> None:
        self.connection_string = connection_string
        self.collection_name = collection_name
        self.catalog = catalog
        self.vector_size = _embed_dimensions() if vector_size is None else vector_size
        self._index_name = f"{catalog}_{collection_name}_embedding"
        self._owner: str | None = None
        self._ready = False
        self._indexed = False

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _cursor(self, timeout: int = 0) -> Iterator[Any]:
        """A cursor in a transaction; *timeout* is seconds per statement."""
        with _pool.connection(self.connection_string) as conn:
            conn.timeout = timeout
            if self._owner is None:
                self._owner = conn.cursor().execute("select user").fetchone()[0]
            cur = conn.cursor()
            try:
                yield cur
            finally:
                with contextlib.suppress(Exception):
                    cur.close()

    def _name(self, suffix: str = "") -> str:
        return ".".join(
            _ident(part)
            for part in (self.catalog, self._owner, self.collection_name + suffix)
        )

    def _catalog_name(self, suffix: str = "") -> str:
        """The table's name in ``SYS_KEYS``, folded: Virtuoso folds the owner."""
        return f"{self.catalog}.{self._owner}.{self.collection_name}{suffix}".upper()

    def _keys(self, cur: Any, suffix: str = "") -> dict[str, str | None]:
        """The table's keys, each with its vector width; empty without a table."""
        cur.execute(
            "select KEY_NAME, "
            "cast(coalesce(DB.DBA.VEC_SQL_INDEX_OPT(KEY_OPTIONS, 'd'), "
            "DB.DBA.VEC_SQL_INDEX_OPT(KEY_OPTIONS, 'dimensions')) as varchar) "
            "from DB.DBA.SYS_KEYS where KEY_MIGRATE_TO is null "
            "and upper(KEY_TABLE) = ?",
            self._catalog_name(suffix),
        )
        return {
            str(_read_text(name)): _read_text(width) for name, width in cur.fetchall()
        }

    def _exists(self, cur: Any) -> bool:
        """Whether the collection is set up; also learns whether it is indexed."""
        if self._ready:
            return True
        # Created last, so it says that setup is complete.
        cur.execute(
            "select count(*) from DB.DBA.SYS_PROCEDURES where upper(P_NAME) = ?",
            self._catalog_name("__load"),
        )
        if not cur.fetchone()[0]:
            return False
        keys = self._keys(cur)
        self._indexed = self._index_name in keys
        width = keys.get(self._index_name)
        if width is None:
            cur.execute(f'select top 1 length("embedding") from {self._name()}')
            row = cur.fetchone()
            width = row[0] if row else None
        if width is not None and int(width) != self.vector_size:
            raise ValueError(
                f"{self.catalog}.{self.collection_name} holds {width}-wide "
                f"embeddings, but EMBED_DIMENSIONS is {self.vector_size}. Set "
                f"EMBED_DIMENSIONS to {width}, or drop the table and ingest again "
                "with the new embedding model."
            )
        self._ready = True
        return True

    def create_index(self, **kwargs: Any) -> str:
        """Ensure the table, its loader and its vector index exist."""
        with _setup_lock, self._cursor() as cur:
            if not self._exists(cur):
                try:
                    self._create(cur)
                except Exception:
                    # Another process may have won the race to create it.
                    if not self._exists(cur):
                        raise
                self._exists(cur)
        return self.collection_name

    def _create(self, cur: Any) -> None:
        """Create what is missing: DDL commits as it goes, so a setup that was
        interrupted is finished by the next one."""
        table, stage = self._name(), self._name("__stage")
        short = f"nvarchar({_PROMOTED_METADATA_LENGTH})"
        keys = self._keys(cur)
        if not keys:
            cur.execute(
                f'create table {table} ("rid" integer identity, '
                '"langchain_id" varchar(36) not null, "content" long varbinary, '
                f'"database_name" {short}, "label" {short}, '
                '"langchain_metadata" long varbinary, "id_key" varchar(40), '
                '"conversation_key" varchar(40), "embedding" long any, '
                'primary key ("rid"))'
            )
        for unique, suffix, columns in (
            ("unique ", "row", '"langchain_id"'),
            ("", "scope", '"database_name", "label"'),
            ("", "id", '"id_key"'),
            ("", "conversation", '"conversation_key"'),
        ):
            name = f"{self.collection_name}_{suffix}"
            if name not in keys:
                cur.execute(
                    f"create {unique}index {_ident(name)} on {table} ({columns})"
                )
        if self._index_name not in keys:
            self._create_vector_index(cur, table)
        if not self._keys(cur, "__stage"):
            cur.execute(
                f"create table {stage} "
                '("sid" varchar(36) primary key, "data" long varbinary)'
            )
        cur.execute(self._loader_sql(table, stage))

    def _create_vector_index(self, cur: Any, table: str) -> None:
        try:
            cur.execute(
                f"create vector index {_ident(self._index_name)} "
                f'on {table} ("embedding") with (dimensions = {self.vector_size}, '
                "distance_metric = 'cosine', hnsw_m = 16, ef_construction = 200, "
                "reduce = 'none', source_kind = 'vector')"
            )
        except Exception:
            # As with pgvector: a missing index costs latency, not correctness.
            logger.warning(
                "VirtuosoVDB: could not build the vector index on %s.%s; every "
                "search will scan the collection. If the error is VEC83, a DBA "
                "must run registry_set('__vvec_passthrough_column', 'on') before "
                "the collection is created",
                self.catalog,
                self.collection_name,
                exc_info=True,
            )

    def _loader_sql(self, table: str, stage: str) -> str:
        def text(position: int) -> str:
            return f"charset_recode(r[{position}], 'UTF-8', '_WIDE_')"

        return f"""create procedure {self._name("__load")}
  (in _sid varchar, in _upsert integer)
{{
  declare a, r any;
  declare i integer;
  a := deserialize(blob_to_string(
    (select "data" from {stage} where "sid" = _sid)));
  for (i := 0; i < length(a); i := i + 1)
    {{
      r := a[i];
      if (_upsert)
        delete from {table} where "langchain_id" = r[0];
      insert into {table} ("langchain_id", "content", "database_name", "label",
          "langchain_metadata", "id_key", "conversation_key", "embedding")
        values (r[0], r[1], {text(2)}, {text(3)}, r[4], r[5], r[6], r[7]);
    }}
  delete from {stage} where "sid" = _sid;
  return length(a);
}}"""

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def run(
        self, records: list, *, upsert: bool = False, by_placement: bool = False
    ) -> int:
        """Create the collection if needed, then write records to it."""
        self.create_index()
        return self.write_to_index(records, upsert=upsert, by_placement=by_placement)

    def write_to_index(
        self,
        records: list,
        batch_size: int = 500,
        *,
        upsert: bool = False,
        by_placement: bool = False,
        **kwargs: Any,
    ) -> int:
        """Write *records* in one transaction and index them; returns the count."""
        if batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        rows, skipped, missing_ids = _build_copy_rows(
            records, upsert=upsert, by_placement=by_placement
        )
        upsert = upsert or by_placement
        duplicates = 0
        if upsert:
            rows, duplicates = _dedupe_copy_rows(rows)
        if not rows:
            return 0
        for row in rows:
            if len(list(row[2])) != self.vector_size:
                raise ValueError(
                    f"expected {self.vector_size} dimensions, not {len(list(row[2]))}"
                )
        self.create_index()

        started = time.perf_counter()
        with self._cursor() as cur:
            for block in self._blocks(rows, batch_size):
                sid = str(uuid.uuid4())
                cur.execute(
                    f"insert into {self._name('__stage')} values (?, ?)", sid, block
                )
                cur.execute(
                    f"select {self._name('__load')}(cast(? as varchar), ?)",
                    sid,
                    int(upsert),
                )
                cur.fetchall()
        written = time.perf_counter() - started
        self._index_pending()
        logger.info(
            "VirtuosoVDB.write_to_index: wrote %d rows into %s (skipped %d, "
            "duplicates %d, without an id %d; write %.2fs, index %.2fs)",
            len(rows),
            self.collection_name,
            skipped,
            duplicates,
            missing_ids,
            written,
            time.perf_counter() - started - written,
        )
        return len(rows)

    @staticmethod
    def _blocks(rows: list, batch_size: int) -> Iterator[bytes]:
        """*rows* packed into blocks of at most *batch_size* rows and 8 MB."""
        block: list[bytes] = []
        size = 0
        for row_id, content, embedding, database, label, metadata in rows:
            values = json.loads(metadata)
            packed = _pack_array(
                [
                    _pack_text(row_id),
                    _pack_text(content),
                    _pack_text(None if database is None else str(database)),
                    _pack_text(None if label is None else str(label)),
                    _pack_text(metadata),
                    _pack_text(_key(values.get("id"))),
                    _pack_text(_key(values.get(_CONVERSATION_FIELD))),
                    _pack_vector(embedding),
                ]
            )
            if len(packed) > _MAX_STAGE_BYTES:
                raise ValueError(
                    f"record id {values.get('id')!r} is too large to store: "
                    f"{len(packed)} bytes"
                )
            if block and (
                len(block) >= batch_size or size + len(packed) > _MAX_STAGE_BYTES
            ):
                yield _pack_array(block)
                block, size = [], 0
            block.append(packed)
            size += len(packed)
        if block:
            yield _pack_array(block)

    def _index_pending(self) -> None:
        """Run the server's index worker until this collection's rows are in.

        The worker takes every index's queue in turn, as its schedule would. A
        failure is not the write's: the rows are committed, and the scheduler
        indexes whatever is left.
        """
        if not self._indexed:
            return
        deadline = time.monotonic() + _INDEX_TIMEOUT_S
        try:
            while True:
                with self._cursor() as cur:
                    pending = self._pending(cur)
                    if not pending:
                        return
                    cur.execute(f"DB.DBA.VEC_SQL_WORKER_TICK({_INDEX_TICK})")
                    left = self._pending(cur)
                if left and time.monotonic() > deadline:
                    break
                if left >= pending:
                    time.sleep(0.5)  # another session's worker holds the queue
            logger.warning(
                "VirtuosoVDB: %d row(s) of %s are not searchable until the "
                "server's index worker reaches them",
                left,
                self.collection_name,
            )
        except Exception:
            logger.warning(
                "VirtuosoVDB: could not run the index worker for %s; new rows are "
                "not searchable until the server's schedule does",
                self.collection_name,
                exc_info=True,
            )

    def _pending(self, cur: Any) -> int:
        cur.execute(
            "select count(*) from DB.DBA.VEC_SQL_QUEUE "
            "where VQ_INDEX = ? and VQ_STATE = 'pending' and VQ_OP <> 'delete'",
            self._index_name,
        )
        return int(cur.fetchone()[0])

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def retrieval(
        self, queries: list, top_k: int = 10, **kwargs: Any
    ) -> list[list[dict]]:
        """The *top_k* nearest rows to each query vector, best first."""
        if top_k <= 0:
            return [[] for _ in queries]
        # Creates the collection when missing and refuses a wrong width, as the
        # Postgres store does.
        self.create_index()
        where = kwargs.get("where") or {}
        condition, params = self._where(where)
        try:
            with self._cursor(_SEARCH_TIMEOUT_S) as cur:
                return [
                    self._search(cur, query, where, condition, params, top_k)
                    for query in queries
                ]
        except Exception as e:
            logger.error("Error in retrieval: %s", e)
            return [[] for _ in queries]

    def retrieval_within(
        self,
        query: list[float],
        within: set[tuple[str, str]],
        *,
        field: str,
        label: str,
        top_k: int,
    ) -> list[dict]:
        """The *top_k* rows nearest *query* among *within*, measured exactly."""
        column = {"id": "id_key", _CONVERSATION_FIELD: "conversation_key"}.get(field)
        if column is None:
            raise ValueError(f"cannot search within metadata field {field!r}")
        if not within or top_k <= 0:
            return []
        hits: list[dict] = []
        try:
            with self._cursor(_SEARCH_TIMEOUT_S) as cur:
                if not self._exists(cur):
                    return []
                for batch in _batches(sorted(within), _IN_BATCH):
                    by_database: dict[str, list[str]] = {}
                    for database, value in batch:
                        by_database.setdefault(database, []).append(str(_key(value)))
                    scopes = " OR ".join(
                        f'("database_name" = ? AND {_in_hashes(column, keys)})'
                        for keys in by_database.values()
                    )
                    condition = f'"label" = ? AND ({scopes})'
                    params = [label, *by_database]
                    if self._count(cur, condition, params) > _MAX_SCAN_ROWS:
                        raise RuntimeError(
                            f"more than {_MAX_SCAN_ROWS} rows to measure"
                        )
                    hits += self._scan(cur, query, condition, params, top_k)
        except Exception as e:
            logger.error("Error in retrieval_within: %s", e)
            return []
        return sorted(hits, key=lambda hit: hit["_distance"])[:top_k]

    def _search(
        self,
        cur: Any,
        query: Iterable[float],
        where: dict[str, Any],
        condition: str,
        params: list[Any],
        top_k: int,
    ) -> list[dict]:
        """The nearest rows: by the index, or measured when that is not enough.

        The index picks its rows before any other condition applies, so a filter
        can leave too few of them. It also leaves out rows still queued for it.
        Either way the matching rows are measured, if they are few; if not, the
        index is asked for more, and what it finds is the answer.
        """
        hits: list[dict] = []
        by_index = self._indexed and set(where) <= {
            _DATABASE_METADATA_COLUMN,
            _LABEL_METADATA_COLUMN,
        }
        if by_index:
            count = max(_MIN_CANDIDATES, top_k * _CANDIDATES_PER_HIT)
            hits = self._from_index(cur, query, where, top_k, count)
            if len(hits) == top_k and not self._pending(cur):
                return hits
        if self._count(cur, condition, params) <= _MAX_SCAN_ROWS:
            return self._scan(cur, query, condition, params, top_k)
        if not by_index:
            raise RuntimeError(
                f"{self.collection_name} has more than {_MAX_SCAN_ROWS} rows to "
                "measure and no index that can answer this search"
            )
        if len(hits) < top_k:
            hits = self._from_index(cur, query, where, top_k, _MAX_CANDIDATES)
        if len(hits) < top_k:
            # Not only a narrow filter: over tight clusters the index reaches
            # the one nearest the query and no other, however many are asked.
            logger.warning(
                "VirtuosoVDB: a search of %s found %d of %d rows; more match, but "
                "the index did not return them and they are too many to measure",
                self.collection_name,
                len(hits),
                top_k,
            )
        return hits

    def _count(self, cur: Any, condition: str, params: list[Any]) -> int:
        cur.execute(
            f"select count(*) from {self._name()}"
            f"{' where ' + condition if condition else ''}",
            *params,
        )
        return int(cur.fetchone()[0])

    def _from_index(
        self,
        cur: Any,
        query: Iterable[float],
        where: dict[str, Any],
        top_k: int,
        count: int,
    ) -> list[dict]:
        """The nearest of the index's *count* best rows that meet *where*.

        ``X_SIMILAR`` leads with the index lookup, where ``VECTOR_DISTANCE`` in
        most positions measures the whole table. It is a similarity from 0 to 1
        (``1 - DISTANCE / 2``), so the condition here excludes nothing.
        """
        wanted = [
            {str(v) for v in _values(where[column])} if column in where else None
            for column in (_DATABASE_METADATA_COLUMN, _LABEL_METADATA_COLUMN)
        ]
        vector, parts = _vector_parameter(query)
        cur.execute(
            f'select top {count} "rid", "database_name", "label", DISTANCE '
            f"from {self._name()} "
            f'where X_SIMILAR("embedding", (select {vector})) > -1 '
            "order by DISTANCE",
            *parts,
        )
        nearest = sorted(
            (float(distance), int(rid))
            for rid, *values, distance in cur.fetchall()
            if distance is not None
            and all(
                allowed is None or _read_text(value) in allowed
                for value, allowed in zip(values, wanted)
            )
        )[:top_k]
        if not nearest:
            return []
        cur.execute(
            'select "rid", "content", "langchain_metadata", "database_name", '
            f'"label" from {self._name()} where "rid" in '
            f"({', '.join(str(rid) for _, rid in nearest)})"
        )
        rows = {int(rid): values for rid, *values in cur.fetchall()}
        return self._hits(
            (*rows[rid], distance) for distance, rid in nearest if rid in rows
        )

    def _scan(
        self,
        cur: Any,
        query: Iterable[float],
        condition: str,
        params: list[Any],
        top_k: int,
    ) -> list[dict]:
        """The nearest rows among those meeting *condition*, each one measured."""
        vector, parts = _vector_parameter(query)
        # The round trip hides the column from the index, whose distance for a
        # row still queued is NULL.
        distance = 'VECTOR_DISTANCE(deserialize(serialize("embedding")), q.v)'
        cur.execute(
            f'select top {int(top_k)} "content", "langchain_metadata", '
            f'"database_name", "label", {distance} '
            f"from {self._name()} cross join (select {vector} as v) q "
            f"{'where ' + condition if condition else ''} order by {distance}",
            *parts,
            *params,
        )
        return self._hits(cur.fetchall())

    @staticmethod
    def _hits(rows: Iterable[Any]) -> list[dict]:
        return [
            {
                "text": _read_long(content),
                "metadata": {
                    **json.loads(_read_long(metadata) or "{}"),
                    _DATABASE_METADATA_COLUMN: _read_text(database),
                    _LABEL_METADATA_COLUMN: _read_text(label),
                },
                "_distance": float(distance),
            }
            for content, metadata, database, label, distance in rows
        ]

    @staticmethod
    def _where(where: dict[str, Any]) -> tuple[str, list[Any]]:
        """SQL and parameters for ``{field: value | [values]}``.

        A field without a column of its own is looked for in the metadata JSON
        as it was written.
        """
        clauses: list[str] = []
        params: list[Any] = []
        for field, value in where.items():
            values = _values(value)
            if field.startswith("$") or any(isinstance(v, dict) for v in values):
                raise ValueError(f"unsupported vector filter: {field!r}")
            if not values:
                clauses.append("1 = 0")
            elif field in (_DATABASE_METADATA_COLUMN, _LABEL_METADATA_COLUMN):
                marks = ", ".join("?" * len(values))
                clauses.append(f"{_ident(field)} IN ({marks})")
                params += [str(v) for v in values]
            else:
                match = (
                    'strstr(blob_to_string("langchain_metadata"), '
                    "cast(? as varchar)) is not null"
                )
                clauses.append("(" + " OR ".join([match] * len(values)) + ")")
                params += [json.dumps({field: v}, default=str)[1:-1] for v in values]
        return " AND ".join(clauses), params

    # ------------------------------------------------------------------
    # Read and delete by id
    # ------------------------------------------------------------------

    def fetch_rows_for_diff(
        self, database_name: str, labels: list[str]
    ) -> dict[str, list[tuple[str, str | None, str]]]:
        """``{metadata id: [(content, embed_model, row id), ...]}``."""
        rows: dict[str, list[tuple[str, str | None, str]]] = {}
        with self._cursor() as cur:
            if not labels or not self._exists(cur):
                return rows
            marks = ", ".join("?" * len(labels))
            cur.execute(
                'select "langchain_metadata", "content", "langchain_id" '
                f'from {self._name()} where "database_name" = ? '
                f'and "label" in ({marks})',
                database_name,
                *labels,
            )
            for metadata, content, row_id in cur.fetchall():
                values = json.loads(_read_long(metadata) or "{}")
                node_id = _json_text(values.get("id"))
                if node_id is not None:
                    rows.setdefault(node_id, []).append(
                        (
                            _read_long(content),
                            _json_text(values.get("embed_model")),
                            str(_read_text(row_id)),
                        )
                    )
        return rows

    def ids_with_content_containing(
        self, node_ids: list[str], fragment: str
    ) -> list[str]:
        """The id of each row among *node_ids* whose text holds *fragment*."""
        by_key = {str(_key(node_id)): node_id for node_id in node_ids}
        found: dict[str, None] = {}
        with self._cursor() as cur:
            if not by_key or not self._exists(cur):
                return []
            for batch in _batches(list(by_key), _IN_BATCH):
                cur.execute(
                    f'select "id_key", "content" from {self._name()} '
                    f"where {_in_hashes('id_key', batch)}"
                )
                for key, content in cur.fetchall():
                    if fragment in _read_long(content):
                        found[by_key[str(_read_text(key))]] = None
        return list(found)

    def stored_placements(
        self, node_ids: list[str], batch_size: int = 5000
    ) -> set[tuple[str, str]]:
        """The ``(metadata id, database_name)`` pairs stored for *node_ids*."""
        by_key = {str(_key(node_id)): node_id for node_id in node_ids}
        found: set[tuple[str, str]] = set()
        with self._cursor() as cur:
            if not by_key or not self._exists(cur):
                return found
            for batch in _batches(list(by_key), min(batch_size, _IN_BATCH)):
                cur.execute(
                    f'select distinct "id_key", "database_name" from {self._name()} '
                    f"where {_in_hashes('id_key', batch)}"
                )
                found.update(
                    (by_key[str(_read_text(key))], _read_text(database) or "")
                    for key, database in cur.fetchall()
                )
        return found

    def _delete(self, conditions: Iterable[tuple[str, list[Any]]]) -> int:
        """Delete the rows meeting any of *conditions*, in one transaction."""
        deleted = 0
        with self._cursor() as cur:
            if not self._exists(cur):
                return 0
            for condition, params in conditions:
                cur.execute(f"delete from {self._name()} where {condition}", *params)
                deleted += max(cur.rowcount, 0)
        logger.info("VirtuosoVDB: deleted %d rows from %s", deleted, self._name())
        return deleted

    def delete_all(self) -> int:
        """Delete every row in the collection; returns how many."""
        return self._delete([("1 = 1", [])])

    def delete_by_database(self, database_name: str) -> list[str]:
        """Delete a database's rows; returns their row ids."""
        with self._cursor() as cur:
            if not self._exists(cur):
                return []
            cur.execute(
                f'select "langchain_id" from {self._name()} where "database_name" = ?',
                database_name,
            )
            ids = [str(_read_text(row[0])) for row in cur.fetchall()]
            if ids:
                cur.execute(
                    f'delete from {self._name()} where "database_name" = ?',
                    database_name,
                )
        return ids

    def delete_by_id(self, node_id: str) -> int:
        """Delete every row whose metadata ``id`` is *node_id*."""
        return self.delete_by_ids([node_id])

    def delete_by_ids(self, node_ids: list[str], batch_size: int = 1000) -> int:
        """Delete every row whose metadata ``id`` is among *node_ids*."""
        if not node_ids:
            return 0
        keys = [str(_key(node_id)) for node_id in dict.fromkeys(node_ids)]
        return self._delete(
            (_in_hashes("id_key", batch), [])
            for batch in _batches(keys, min(batch_size, _IN_BATCH))
        )

    def delete_by_conversation(
        self,
        database_name: str,
        conversation_id: str,
        *,
        keep_ids: list[str] | None = None,
    ) -> int:
        """Delete one transcript's rows in a database, sparing *keep_ids*."""
        conversation = _in_hashes("conversation_key", [str(_key(conversation_id))])
        scope = f'"database_name" = ? and {conversation}'
        if not keep_ids:
            return self._delete([(scope, [database_name])])
        keep = {_key(node_id) for node_id in keep_ids}
        with self._cursor() as cur:
            if not self._exists(cur):
                return 0
            cur.execute(
                f'select "langchain_id", "id_key" from {self._name()} where {scope}',
                database_name,
            )
            stale = [
                str(_read_text(row_id))
                for row_id, key in cur.fetchall()
                if _read_text(key) not in keep
            ]
        return self._delete(
            (_in_hashes("langchain_id", batch), [])
            for batch in _batches(stale, _IN_BATCH)
        )

    def delete_superseded(
        self, old_rows: dict[str, list[str]], batch_size: int = 1000
    ) -> int:
        """Delete the given old rows of each node, sparing the row an upsert wrote."""
        keep = {str(_row_id({"id": node_id})) for node_id in old_rows}
        old = [
            str(uuid.UUID(row_id))
            for rows in old_rows.values()
            for row_id in rows
            if row_id not in keep
        ]
        if not old:
            return 0
        return self._delete(
            (_in_hashes("langchain_id", batch), [])
            for batch in _batches(old, min(batch_size, _IN_BATCH))
        )

    def delete_placements(
        self,
        placements: list[tuple[str, str]],
        batch_size: int = 5000,
        *,
        keep_placement_rows: bool = False,
    ) -> int:
        """Delete the rows of each ``(metadata id, database_name)``."""
        by_database: dict[str, list[str]] = {}
        for node_id, database in placements:
            by_database.setdefault(database, []).append(node_id)

        def conditions() -> Iterator[tuple[str, list[Any]]]:
            for database, node_ids in by_database.items():
                scope = '"database_name" = ?'
                if database == "":
                    scope = '("database_name" = ? or "database_name" is null)'
                for batch in _batches(node_ids, min(batch_size, _IN_BATCH)):
                    condition = (
                        f"{scope} and "
                        f"{_in_hashes('id_key', [str(_key(i)) for i in batch])}"
                    )
                    if keep_placement_rows:
                        kept = [placement_row_id(i, database) for i in batch]
                        condition += f" and not ({_in_hashes('langchain_id', kept)})"
                    yield condition, [database]

        return self._delete(conditions()) if by_database else 0

    def close(self) -> None:
        """Release this store's handle; idle connections stay pooled."""
