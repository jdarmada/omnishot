"""
Elasticsearch helpers for the b-roll indices (1024-d cosine).

The same chunks are indexed once per vector-index flavour (see ``VARIANTS``) so
their size, build time and search latency can be compared side by side.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from dataclasses import asdict, dataclass

from elasticsearch import Elasticsearch, helpers

logger = logging.getLogger("omnishot")


@dataclass(frozen=True)
class IndexVariant:
    """One way of storing and searching the same dense vectors."""

    id: str
    label: str
    storage: str  # how each vector is stored
    description: str
    index_options: dict


VARIANTS: tuple[IndexVariant, ...] = (
    IndexVariant(
        "flat",
        "Brute force",
        "float32",
        "Exact search: float32",
        {"type": "flat"},
    ),
    IndexVariant(
        "hnsw",
        "HNSW",
        "int8",
        "HNSW search: int8",
        {"type": "int8_hnsw"},
    ),
    IndexVariant(
        "bbq",
        "BBQ",
        "bit",
        "HNSW search: binary",
        {"type": "bbq_hnsw"},
    ),
    IndexVariant(
        "diskbbq",
        "DiskBBQ",
        "bit",
        "IVF search: binary",
        {"type": "bbq_disk"},
    ),
)
DEFAULT_VARIANT = "hnsw"


def get_variant(variant_id: str) -> IndexVariant:
    """Return the variant with this id, or raise ``KeyError``."""
    for v in VARIANTS:
        if v.id == variant_id:
            return v
    raise KeyError(variant_id)


def index_name(base: str, variant_id: str) -> str:
    """Elasticsearch index name holding ``variant_id`` (e.g. ``broll-bbq``)."""
    return f"{base}-{variant_id}"


@dataclass
class ChunkDoc:
    chunk_id: str
    clip_id: str
    path: str
    start_sec: float
    end_sec: float
    duration: float
    strategy: str
    uploaded_at: str
    uploader: str
    tags: list
    transcript: str | None
    embedding: list


def es_client() -> Elasticsearch:
    """Connect to any Elasticsearch deployment.

    Local Docker:   ES_URL=http://localhost:9200 (no key)
    Cloud managed:  ES_CLOUD_ID=<cloud id> + ES_API_KEY, or ES_URL + ES_API_KEY
    Serverless:     ES_URL=https://<project>.es.<region>... + ES_API_KEY
    """
    url = os.environ.get("ES_URL")
    cloud_id = os.environ.get("ES_CLOUD_ID")
    api_key = os.environ.get("ES_API_KEY")

    kwargs: dict = {"request_timeout": 120}
    if api_key:
        kwargs["api_key"] = api_key

    if cloud_id:
        return Elasticsearch(cloud_id=cloud_id, **kwargs)
    if not url:
        raise RuntimeError(
            "No Elasticsearch configured. In .env set either ES_URL "
            "(http://localhost:9200 for local Docker; your endpoint URL for "
            "Elastic Cloud or Serverless, plus ES_API_KEY) or ES_CLOUD_ID + "
            "ES_API_KEY for a managed Cloud deployment."
        )
    return Elasticsearch(url, **kwargs)


def create_index(
    es: Elasticsearch,
    name: str,
    dims: int = 1024,
    index_options: dict | None = None,
) -> None:
    """Create ``name`` if missing; ``index_options`` defaults to plain HNSW."""
    if es.indices.exists(index=name):
        return

    mappings = {
        "properties": {
            "chunk_id": {"type": "keyword"},
            "clip_id": {"type": "keyword"},
            "path": {"type": "keyword", "index": False},
            "start_sec": {"type": "float"},
            "end_sec": {"type": "float"},
            "duration": {"type": "float"},
            "strategy": {"type": "keyword"},
            "uploaded_at": {"type": "date"},
            "uploader": {"type": "keyword"},
            "tags": {"type": "keyword"},
            "transcript": {"type": "text", "analyzer": "english"},
            "embedding": {
                "type": "dense_vector",
                "dims": dims,
                "index": True,
                "similarity": "cosine",
                "index_options": index_options or {"type": "hnsw"},
            },
        }
    }
    # One shard keeps the flavours comparable (same segment layout).
    es.indices.create(
        index=name, mappings=mappings, settings={"number_of_shards": 1}
    )
    logger.info(
        "Created index '%s' (%d-d cosine %s)",
        name,
        dims,
        (index_options or {"type": "hnsw"})["type"],
    )


def list_ids(es: Elasticsearch, name: str) -> set[str]:
    """Every document id in ``name`` (empty set when the index is missing)."""
    if not es.indices.exists(index=name):
        return set()
    return {
        h["_id"]
        for h in helpers.scan(es, index=name, query={"query": {"match_all": {}}}, _source=False)
    }


def delete_ids(es: Elasticsearch, name: str, ids: Iterable[str]) -> None:
    """Bulk-delete documents by id; missing ids are ignored."""
    actions = ({"_op_type": "delete", "_index": name, "_id": i} for i in ids)
    helpers.bulk(es, actions, raise_on_error=False)


def index_stats(es: Elasticsearch, name: str) -> dict:
    """Document count, on-disk size and off-heap vector file sizes (None if unavailable)."""
    out: dict = {"docs": None, "size_bytes": None, "off_heap": None}
    try:
        prim = es.indices.stats(index=name, metric=["docs", "store"])["_all"]["primaries"]
        out["docs"] = prim["docs"]["count"]
        out["size_bytes"] = prim["store"]["size_in_bytes"]
    except Exception:
        return out
    try:
        prim = es.indices.stats(index=name, metric=["dense_vector"])["_all"]["primaries"]
        out["off_heap"] = prim.get("dense_vector", {}).get("off_heap")
    except Exception:
        pass  # older deployments don't report per-file vector sizes
    return out


# Reason of the first failed document of the latest bulk, per index (for the UI).
last_bulk_error: dict[str, str] = {}


def bulk_index(es: Elasticsearch, name: str, docs: Iterable[ChunkDoc], chunk_size: int = 100) -> int:
    """Bulk-index ``docs`` in requests of ``chunk_size`` documents; returns how many succeeded."""
    actions = (
        {"_index": name, "_id": d.chunk_id, "_source": asdict(d)} for d in docs
    )
    success, errors = helpers.bulk(es, actions, chunk_size=chunk_size, raise_on_error=False)
    if errors:
        err = next(iter(errors[0].values()), {}).get("error", {})
        last_bulk_error[name] = err.get("reason") or str(errors[0])
        logger.warning("%d bulk indexing errors", len(errors))
        for e in errors[:3]:
            logger.warning("  %s", e)
    return success


def abbreviate_vector(vector: list[float], keep: int = 6) -> list:
    """First values of a vector and a note on how many are left out: readable in a debug view."""
    if len(vector) <= keep:
        return list(vector)
    return [*(round(x, 5) for x in vector[:keep]), f"… {len(vector) - keep} more values"]


def knn_search(
    es: Elasticsearch,
    index: str,
    query_vector: list[float],
    k: int = 10,
    num_candidates: int = 100,
    filter_clauses: list | None = None,
    must_not_clauses: list | None = None,
    trace: dict | None = None,
    trace_hits: int = 10,
) -> list[dict]:
    """Nearest chunks of ``query_vector``, best first.

    When ``trace`` is given it receives the search as sent to Elasticsearch (``request``, with the
    vector abbreviated) and as answered (``response``, limited to ``trace_hits`` hits).
    """
    knn: dict = {
        "field": "embedding",
        "query_vector": query_vector,
        "k": k,
        "num_candidates": num_candidates,
    }
    if filter_clauses or must_not_clauses:
        # The filter is applied while the graph is searched, so k results come back even when it is selective.
        knn["filter"] = {
            "bool": {
                **({"filter": filter_clauses} if filter_clauses else {}),
                **({"must_not": must_not_clauses} if must_not_clauses else {}),
            }
        }
    res = es.search(
        index=index,
        knn=knn,
        size=k,
        source_excludes=["embedding"],
    )
    if trace is not None:
        all_hits = res["hits"]["hits"]
        trace["request"] = {
            "index": index,
            "knn": {**knn, "query_vector": abbreviate_vector(query_vector)},
            "size": k,
            "_source": {"excludes": ["embedding"]},
        }
        trace["response"] = {
            "took": res.get("took"),
            "timed_out": res.get("timed_out"),
            "hits": {
                "total": res["hits"].get("total"),
                "max_score": res["hits"].get("max_score"),
                "hits": all_hits[:trace_hits],
            },
            **({"omitted_hits": len(all_hits) - trace_hits} if len(all_hits) > trace_hits else {}),
        }
    return [
        {**hit["_source"], "_score": hit["_score"]} for hit in res["hits"]["hits"]
    ]
