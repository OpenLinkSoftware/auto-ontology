# Virtuoso as the vector store

Vectors live in Postgres (pgvector) by default. With `VDB_BACKEND=virtuoso` they
live in Virtuoso instead, reached over ODBC. Everything else stays in Postgres,
which is still required. Experimental.

## Requirements

- A Virtuoso server with SQL vector indexes (tested on 07.20.3243), an account
  that can create tables and procedures, and may run
  `DB.DBA.VEC_SQL_WORKER_TICK`.
- `uv sync --extra odbc`, an ODBC driver manager and the Virtuoso ODBC driver on
  every host that runs the API or ingestion. The container images have none of
  them. With iODBC, see the notes in [connections.md](connections.md).
- Indexes over precomputed vectors switched on while a collection is created:

  ```sql
  registry_set ('__vvec_passthrough_column', 'on');
  ```

  This is a server-wide setting, off by default. Searches and writes do not need
  it. A collection created without it has no index, logs a warning, and answers
  every search by a scan, which it refuses past 20,000 rows.

## Settings

| Variable | Meaning |
|---|---|
| `VDB_BACKEND` | `postgres` (default) or `virtuoso` |
| `VIRTUOSO_VDB_CONNECTION` | ODBC connection string, e.g. `DSN=Virtuoso` |
| `VIRTUOSO_VDB_USER`, `VIRTUOSO_VDB_PASSWORD` | Login, unless the DSN has one. Neither may contain `;` |
| `VIRTUOSO_VDB_CATALOG` | Catalog of the tables; default `AUTO_ONTOLOGY` |

`EMBED_DIMENSIONS` applies as it does to Postgres. Switching stores moves no
data: ingest again after changing `VDB_BACKEND`.

## How it differs from pgvector

- **Loading.** Rows are packed into blocks of up to 8 MB, sent as one value, and
  unpacked by a stored procedure. One call per row costs a network round trip
  each.
- **Indexing.** Virtuoso indexes new vectors from a queue, on a schedule. A write
  runs that worker itself after it commits, so its rows are searchable when it
  returns. The worker serves every vector index on the server, not only these.
- **Searches** go through `X_SIMILAR`, which leads with the index lookup. The
  index picks its rows before a filter applies, so the store takes 200 or more
  and filters them itself. When too few are left, or rows are still queued, it
  measures the matching rows one by one, but never more than 20,000: a scan of
  millions can stop the server from answering. Past that it asks the index for
  10,000 rows, and a selective filter may then return fewer hits than asked for,
  with a warning in the log. A search has 30 seconds.
- **Text** is stored as UTF-8 in `LONG VARBINARY`, because the ODBC driver garbles
  a long `NVARCHAR` value.

## Tests

`auto_ontology/vdb/tests/test_virtuoso_live.py` runs against a server when
`VIRTUOSO_VDB_TEST=1` and the variables above are set. It creates one collection
in `VIRTUOSO_VDB_CATALOG` (default `AOTEST`) and drops it.
