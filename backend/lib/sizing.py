"""
Disk / off-heap RAM / indexing-time projections for the vector index types.

Two bases are offered:
- ``theory``: formulas from the Elasticsearch "Tune approximate kNN search" guide;
- ``measured``: per-vector costs observed on the local corpus, scaled linearly.

Vector data is memory-mapped: it lives in the OS page cache ("off-heap RAM"),
not in the JVM heap, so the heap does not grow with the number of vectors.
"""

from __future__ import annotations

import math

PROJECTION_SIZES = (1_000_000, 10_000_000, 100_000_000)

# Lucene files that must stay in the page cache for fast search, per index type.
# Raw float vectors (.vec) of quantized indexes stay on disk (rescoring only).
RAM_FILES: dict[str, tuple[str, ...]] = {
    "flat": ("vec",),
    "hnsw": ("vec", "vex"),
    "int8_hnsw": ("veq", "vex"),
    "bbq_hnsw": ("veb", "vex"),
    "bbq_disk": ("cenivf", "clivf"),
}


def measured_ram_bytes(index_type: str, off_heap: dict | None) -> int | None:
    """Page-cache working set of an existing index, from ``_stats`` off-heap sizes."""
    if not off_heap:
        return None
    return sum(off_heap.get(f"total_{ext}_size_bytes", 0) for ext in RAM_FILES[index_type])


def theoretical(
    index_type: str,
    n: int,
    dims: int = 1024,
    m: int = 16,
    vectors_per_cluster: int = 384,
) -> dict[str, int]:
    """Estimated ``disk`` and ``ram`` (off-heap) bytes for ``n`` float32 vectors."""
    raw = n * dims * 4
    graph = n * 4 * m
    if index_type == "flat":
        return {"disk": raw, "ram": raw}
    if index_type == "hnsw":
        return {"disk": raw + graph, "ram": raw + graph}
    if index_type == "int8_hnsw":
        quantized = n * (dims + 4)  # one byte per dimension + a corrective term
        return {"disk": raw + quantized + graph, "ram": quantized + graph}
    quantized = n * (math.ceil(dims / 64) * 8 + 14)  # 1-bit BBQ + corrective terms
    if index_type == "bbq_hnsw":
        return {"disk": raw + quantized + graph, "ram": quantized + graph}
    if index_type == "bbq_disk":
        centroids = math.ceil(n / vectors_per_cluster) * (dims + 16)
        # Upper bound: a vector may be written to a second cluster.
        clusters = n * 2 * (math.ceil(dims / 8) + 16)
        return {"disk": raw + centroids + clusters, "ram": centroids + clusters}
    raise KeyError(index_type)


def project_measured(
    sizes: tuple[int, ...],
    docs: int | None,
    store_bytes: int | None,
    ram_bytes: int | None,
    build_s: float,
    built_chunks: int,
) -> dict[int, dict[str, float | None]]:
    """Scale per-vector costs observed locally to each size in ``sizes``."""
    disk_pv = store_bytes / docs if docs and store_bytes is not None else None
    ram_pv = ram_bytes / docs if docs and ram_bytes is not None else None
    time_pv = build_s / built_chunks if built_chunks else None
    return {
        n: {
            "disk": None if disk_pv is None else disk_pv * n,
            "ram": None if ram_pv is None else ram_pv * n,
            "build_s": None if time_pv is None else time_pv * n,
        }
        for n in sizes
    }
