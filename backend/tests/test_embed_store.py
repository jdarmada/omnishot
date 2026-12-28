"""One-file-per-chunk embeddings cache."""

import pytest

from backend.lib.embed_store import EmbedStore


def test_roundtrip_layout_and_missing_ids(tmp_path):
    store = EmbedStore(tmp_path)
    assert "pzyn__001__00" not in store
    store["pzyn__001__00"] = [0.5, 1.0]
    assert (tmp_path / "pzyn" / "pzyn__001__00.json").is_file()
    assert "pzyn__001__00" in store
    assert store["pzyn__001__00"] == [0.5, 1.0]
    assert store.get("nope__000__00") is None
    with pytest.raises(KeyError):
        store["nope__000__00"]
    assert store.pop("pzyn__001__00") == [0.5, 1.0]
    assert "pzyn__001__00" not in store


def test_clip_names_may_contain_double_underscores(tmp_path):
    store = EmbedStore(tmp_path)
    store["a__b__002__07"] = [1.0]
    assert (tmp_path / "a__b" / "a__b__002__07.json").is_file()


def test_corrupt_file_counts_as_missing(tmp_path):
    store = EmbedStore(tmp_path)
    store["a__000__00"] = [1.0]
    store.path("a__000__00").write_text("[1.0, 2")  # damaged on disk
    with pytest.raises(KeyError):
        store["a__000__00"]
    assert "a__000__00" not in store  # and it was dropped so the chunk is embedded again


def test_writes_leave_no_temp_files(tmp_path):
    store = EmbedStore(tmp_path)
    for i in range(3):
        store[f"a__000__{i:02d}"] = [float(i)]
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == [f"a__000__{i:02d}.json" for i in range(3)]
