#!/usr/bin/env python3
"""Delete every Omnishot index (``<BROLL_INDEX>-<variant>`` and the legacy ``<BROLL_INDEX>``).

Works on any deployment configured in ``.env`` (local Docker, Elastic Cloud,
Serverless). Only these indexes are touched; the cluster itself is left alone.
The local embed cache is kept, so the backend re-indexes without calling Jina.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from lib.index_elastic import VARIANTS, es_client, index_name  # noqa: E402


def main() -> int:
    load_dotenv(ROOT / ".env")
    base = os.environ.get("BROLL_INDEX", "broll")
    es = es_client()
    deleted = []
    for name in [index_name(base, v.id) for v in VARIANTS] + [base]:
        if es.indices.exists(index=name):
            es.indices.delete(index=name)
            deleted.append(name)
    print(f"deleted {len(deleted)} indexes" + (f": {', '.join(deleted)}" if deleted else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
