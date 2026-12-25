"""Deterministic identifiers for PDF documents and extracted content."""

from __future__ import annotations

import hashlib
from pathlib import Path


def hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def document_id(source: str | bytes | Path) -> str:
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, Path):
        data = source.read_bytes()
    elif isinstance(source, str):
        path = Path(source)
        if path.is_file():
            data = path.read_bytes()
        else:
            data = source.encode("utf-8")
    else:
        data = bytes(source)
    return hash_bytes(data)


def element_id(
    document_hash: str,
    page: int,
    element_type: str,
    content: str,
    ordinal: int = 0,
) -> str:
    normalized = " ".join(content.split())
    identity = (
        f"{document_hash}:{page}:{element_type}:{ordinal}:{normalized}"
    )
    return hash_bytes(identity.encode("utf-8"))


def chunk_id(element_hash: str, chunk_index: int) -> str:
    return hash_bytes(f"{element_hash}:{chunk_index}".encode())


def asset_id(document_hash: str, page: int, ordinal: int) -> str:
    return hash_bytes(f"{document_hash}:{page}:image:{ordinal}".encode())
