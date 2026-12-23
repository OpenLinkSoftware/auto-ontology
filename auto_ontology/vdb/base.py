# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the rest of the codebase needs from a vector store.

:class:`~auto_ontology.vdb.postgres.PostgresVDB` is the reference
implementation, and its docstrings define each method's behavior.
"""

from __future__ import annotations

from typing import Any, Protocol


class VectorStore(Protocol):
    """One collection of embedded records, searched by cosine distance."""

    #: ``"dict"``: ``retrieval``'s ``where`` is ``{field: value | [values]}``.
    metadata_filter_format: str
    collection_name: str

    def create_index(self, **kwargs: Any) -> str: ...

    def write_to_index(
        self,
        records: list,
        batch_size: int = 500,
        *,
        upsert: bool = False,
        by_placement: bool = False,
        **kwargs: Any,
    ) -> int: ...

    def run(
        self, records: list, *, upsert: bool = False, by_placement: bool = False
    ) -> int: ...

    def retrieval(
        self, queries: list, top_k: int = 10, **kwargs: Any
    ) -> list[list[dict]]: ...

    def retrieval_within(
        self,
        query: list[float],
        within: set[tuple[str, str]],
        *,
        field: str,
        label: str,
        top_k: int,
    ) -> list[dict]: ...

    def fetch_rows_for_diff(
        self, database_name: str, labels: list[str]
    ) -> dict[str, list[tuple[str, str | None, str]]]: ...

    def ids_with_content_containing(
        self, node_ids: list[str], fragment: str
    ) -> list[str]: ...

    def stored_placements(
        self, node_ids: list[str], batch_size: int = 5000
    ) -> set[tuple[str, str]]: ...

    def delete_all(self) -> int: ...

    def delete_by_database(self, database_name: str) -> list[str]: ...

    def delete_by_id(self, node_id: str) -> int: ...

    def delete_by_ids(self, node_ids: list[str], batch_size: int = 1000) -> int: ...

    def delete_by_conversation(
        self,
        database_name: str,
        conversation_id: str,
        *,
        keep_ids: list[str] | None = None,
    ) -> int: ...

    def delete_superseded(
        self, old_rows: dict[str, list[str]], batch_size: int = 1000
    ) -> int: ...

    def delete_placements(
        self,
        placements: list[tuple[str, str]],
        batch_size: int = 5000,
        *,
        keep_placement_rows: bool = False,
    ) -> int: ...

    def close(self) -> None: ...
