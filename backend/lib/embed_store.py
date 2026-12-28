"""Embeddings cache: one small JSON file per chunk, next to the chunk's video.

    chunks/pzynLgMWqKI/pzynLgMWqKI__001__00.mp4    the chunk
    chunks/pzynLgMWqKI/pzynLgMWqKI__001__00.json   its Jina vector

Each file is written atomically (temp file, then rename), so a stopped process
leaves a chunk either embedded or not, never half-written, and ``ls`` shows how far
a clip got. Vectors are read on demand instead of being held in memory. Stale
files are dropped with their folder when the source clip changes (see
``chunk_video.prepare_clip_dir``).

It behaves like a ``dict[str, list[float]]`` (``in``, ``[]``, ``get``, ``pop``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path


class EmbedStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, chunk_id: str) -> Path:
        # chunk id = "<clip>__<scene>__<window>"; the clip name may itself contain "__"
        clip_id = chunk_id.rsplit("__", 2)[0]
        return self.root / clip_id / f"{chunk_id}.json"

    def __contains__(self, chunk_id: object) -> bool:
        return isinstance(chunk_id, str) and self.path(chunk_id).is_file()

    def __getitem__(self, chunk_id: str) -> list[float]:
        path = self.path(chunk_id)
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            raise KeyError(chunk_id) from None
        except ValueError:  # corrupt file (disk error): treat as not embedded
            path.unlink(missing_ok=True)
            raise KeyError(chunk_id) from None

    def __setitem__(self, chunk_id: str, vector: list[float]) -> None:
        path = self.path(chunk_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(vector, separators=(",", ":")))
        os.replace(tmp, path)

    def get(self, chunk_id: str, default=None):
        try:
            return self[chunk_id]
        except KeyError:
            return default

    def pop(self, chunk_id: str, default=None):
        value = self.get(chunk_id, default)
        self.path(chunk_id).unlink(missing_ok=True)
        return value
