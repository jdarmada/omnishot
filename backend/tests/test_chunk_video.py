"""Scene window planning and frame accurate extraction tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend.lib import chunk_video as chunking


@pytest.mark.parametrize("start", [0.0, 17.25])
@pytest.mark.parametrize(
    ("duration", "expected"),
    [
        (1.5, [(0, 1.5)]),
        (3, [(0, 3)]),
        (4, [(0, 2), (2, 4)]),
        (5, [(0, 2.5), (2.5, 5)]),
        (6.5, [(0, 3), (3.5, 6.5)]),
        (9.6, [(0, 3), (3.3, 6.3), (6.6, 9.6)]),
        (12, [(0, 3), (3, 6), (6, 9), (9, 12)]),
    ],
)
def test_scene_windows(start, duration, expected):
    windows = chunking.scene_windows(start, start + duration)
    assert [x for w in windows for x in w] == pytest.approx(
        [start + x for w in expected for x in w]
    )
    assert all(start <= a < b <= start + duration + 1e-9 and b - a <= 3 + 1e-9 for a, b in windows)
    assert all(left[1] <= right[0] + 1e-9 for left, right in zip(windows, windows[1:], strict=False))


@pytest.mark.parametrize("duration", [30, 31, 60, 600])
def test_scene_windows_cap_at_ten_spread_evenly(duration):
    windows = chunking.scene_windows(0, duration)
    assert len(windows) == 10
    assert windows[0][0] == 0
    assert windows[-1][1] == duration
    assert all(b - a == pytest.approx(3) for a, b in windows)
    gaps = [right[0] - left[1] for left, right in zip(windows, windows[1:], strict=False)]
    assert gaps == pytest.approx([gaps[0]] * 9)


@pytest.mark.parametrize("start,end", [(1, 1), (5, 2), (0, float("nan")), (float("inf"), 5), (0, float("inf"))])
def test_invalid_scene_windows(start, end):
    assert chunking.scene_windows(start, end) == []


def _timecode(seconds):
    return Mock(get_seconds=Mock(return_value=seconds))


def test_chunk_video_metadata_and_extraction(monkeypatch, tmp_path):
    detected = [(10.0, 17.0), (17.0, 17.0), (20.0, 24.0)]
    detect = Mock(return_value=[(_timecode(a), _timecode(b)) for a, b in detected])
    extract = Mock()
    monkeypatch.setattr(chunking, "detect", detect)
    monkeypatch.setattr(chunking, "_ffmpeg_extract", extract)
    frame_rate = Mock(return_value=24.0)
    monkeypatch.setattr(chunking, "_frame_rate", frame_rate)
    source = tmp_path / "sample.mp4"
    source.write_bytes(b"sample")
    output = tmp_path / "chunks"

    chunks = chunking.chunk_video(source, output)

    expected = [(0, 0, 10, 13), (0, 1, 14, 17), (2, 0, 20, 22), (2, 1, 22, 24)]
    assert output.is_dir()
    assert chunking.CHUNKING_VERSION == "scene-windows-v2"
    assert len(chunks) == len(expected)
    for chunk, (scene, window, start, end), call in zip(chunks, expected, extract.call_args_list, strict=True):
        expected_id = f"sample__{scene:03d}__{window:02d}"
        assert chunk.clip_id == "sample"
        assert chunk.chunk_id == expected_id
        assert chunk.path == output / "sample" / f"{expected_id}.mp4"
        assert (chunk.start_sec, chunk.end_sec, chunk.duration) == (start, end, end - start)
        assert chunk.strategy == chunking.CHUNKING_VERSION
        assert call.args == (source, chunk.path, start, end)
    detect.assert_called_once()
    frame_rate.assert_called_once_with(source)


def test_no_scenes_fallback_uses_one_continuous_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[]))
    duration = Mock(return_value=7.0)
    monkeypatch.setattr(chunking, "_duration", duration)
    extract = Mock()
    monkeypatch.setattr(chunking, "_ffmpeg_extract", extract)
    monkeypatch.setattr(chunking, "_frame_rate", Mock(return_value=24.0))
    source = tmp_path / "fallback.mp4"
    source.write_bytes(b"fallback")

    chunks = chunking.chunk_video(source, tmp_path / "chunks")

    assert [(c.start_sec, c.end_sec) for c in chunks] == [(0, 3), (4, 7)]
    assert [c.chunk_id for c in chunks] == [
        f"fallback__000__{i:02d}" for i in range(2)
    ]
    duration.assert_called_once_with(source)
    assert extract.call_count == 2


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe unavailable")
def test_broken_chunk_files_are_extracted_again(monkeypatch, tmp_path):
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libx264" not in encoders:
        pytest.skip("ffmpeg libx264 encoder unavailable")
    source = tmp_path / "src.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:r=24",
        "-frames:v", "96", "-c:v", "libx264", str(source),
    ], check=True)
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[(_timecode(0), _timecode(2))]))
    out = tmp_path / "chunks"
    chunk = chunking.chunk_video(source, out)[0]
    assert chunking._has_video_stream(chunk.path)
    assert not list(out.glob(".*.part.mp4"))  # no temp file is left behind

    good = chunk.path.read_bytes()
    chunk.path.write_bytes(good[:40])  # an interrupted run: header, no stream
    assert not chunking._has_video_stream(chunk.path)
    chunking.chunk_video(source, out)
    assert chunk.path.read_bytes() == good or chunking._has_video_stream(chunk.path)


def test_progress_callback_reports_detection_then_each_chunk(monkeypatch, tmp_path):
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[(_timecode(0), _timecode(7))]))
    monkeypatch.setattr(chunking, "_frame_rate", Mock(return_value=24.0))
    monkeypatch.setattr(chunking, "_ffmpeg_extract", Mock())
    source = tmp_path / "src.mp4"
    source.write_bytes(b"x")
    events = []
    chunking.chunk_video(source, tmp_path / "chunks", on_progress=lambda *e: events.append(e))
    assert events == [
        ("detecting scenes", 0, 0), ("extracting chunks", 0, 2),
        ("extracting chunks", 1, 2), ("extracting chunks", 2, 2),
    ]


def test_valid_chunk_files_are_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[(_timecode(0), _timecode(2))]))
    monkeypatch.setattr(chunking, "_frame_rate", Mock(return_value=24.0))
    monkeypatch.setattr(chunking, "_has_video_stream", Mock(return_value=True))
    extract = Mock()
    monkeypatch.setattr(chunking, "_ffmpeg_extract", extract)
    source = tmp_path / "src.mp4"
    source.write_bytes(b"x")
    chunking.chunk_video(source, tmp_path / "chunks")
    extract.assert_not_called()


def _stub_chunking(monkeypatch):
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[(_timecode(0), _timecode(1.5))]))
    monkeypatch.setattr(chunking, "_frame_rate", Mock(return_value=24.0))
    monkeypatch.setattr(chunking, "_ffmpeg_extract", Mock())


def test_chunk_ids_are_stable_and_a_changed_source_resets_its_folder(monkeypatch, tmp_path):
    _stub_chunking(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"initial")
    output = tmp_path / "chunks"
    first = chunking.chunk_video(source, output)[0]
    assert first.chunk_id == "source__000__00"
    vector = output / "source" / "source__000__00.json"  # an embedding stored next to the chunk
    vector.write_text("[1.0]")

    chunking.chunk_video(source, output)  # same file: everything is kept
    assert vector.exists()

    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert chunking.chunk_video(source, output)[0].chunk_id == first.chunk_id
    assert not vector.exists()  # modified time changed: the stale embedding is gone

    vector.write_text("[2.0]")
    source.write_bytes(b"changed size")
    chunking.chunk_video(source, output)
    assert not vector.exists()  # so does a size change


def test_new_chunking_version_resets_the_folder(monkeypatch, tmp_path):
    _stub_chunking(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    output = tmp_path / "chunks"
    chunking.chunk_video(source, output)
    vector = output / "source" / "source__000__00.json"
    vector.write_text("[1.0]")
    monkeypatch.setattr(chunking, "CHUNKING_VERSION", "scene-windows-next")
    chunking.chunk_video(source, output)
    assert not vector.exists()


def test_folder_without_source_file_is_adopted(monkeypatch, tmp_path):
    """Embeddings restored from Elasticsearch land before the first chunking: keep them."""
    _stub_chunking(monkeypatch)
    source = tmp_path / "source.mp4"
    source.write_bytes(b"x")
    vector = tmp_path / "chunks" / "source" / "source__000__00.json"
    vector.parent.mkdir(parents=True)
    vector.write_text("[1.0]")
    chunking.chunk_video(source, tmp_path / "chunks")
    assert vector.exists()


def test_two_files_with_the_same_name_are_reported(monkeypatch, tmp_path):
    _stub_chunking(monkeypatch)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first, second = tmp_path / "a" / "clip.mp4", tmp_path / "b" / "clip.mp4"
    first.write_bytes(b"one")
    second.write_bytes(b"two!")
    chunking.chunk_video(first, tmp_path / "chunks")
    with pytest.raises(chunking.ClipNameCollision):
        chunking.chunk_video(second, tmp_path / "chunks")
    first.unlink()  # the first one moved away: its name is free again
    chunking.chunk_video(second, tmp_path / "chunks")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe unavailable")
def test_chunk_video_skips_frameless_fractional_tail(monkeypatch, tmp_path):
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libx264" not in encoders:
        pytest.skip("ffmpeg libx264 encoder unavailable")
    source = tmp_path / "fractional-fps.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
        "color=c=red:s=64x64:r=30000/1001", "-frames:v", "90", "-c:v", "libx264", str(source),
    ], check=True)
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[]))

    chunks = chunking.chunk_video(source, tmp_path / "chunks")

    # ~3.003 s: two ~1.5 s halves that together cover every one of the 90 frames.
    assert len(chunks) == 2
    assert chunks[0].end_sec == pytest.approx(chunks[1].start_sec)
    frames = 0
    for chunk in chunks:
        streams = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_streams", "-of", "json", str(chunk.path),
        ]))["streams"]
        assert len(streams) == 1
        assert streams[0]["codec_type"] == "video"
        frames += int(streams[0]["nb_read_frames"])
    assert frames == 90


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe unavailable")
@pytest.mark.parametrize("with_audio", [False, True])
def test_ffmpeg_extract_non_keyframe_window(tmp_path: Path, with_audio):
    encoders = subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"], text=True)
    if "libx264" not in encoders:
        pytest.skip("ffmpeg libx264 encoder unavailable")
    source = tmp_path / "long-gop.mp4"
    target = tmp_path / "window.mp4"
    audio_input = ["-f", "lavfi", "-i", "sine=frequency=440:duration=3", "-c:a", "aac"] if with_audio else []
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
            "color=c=black:s=64x64:r=24:d=3,drawbox=color=red:t=fill:enable='gte(t,1)*lt(t,2)'",
            *audio_input,
            "-c:v", "libx264", "-g", "240", "-keyint_min", "240", "-sc_threshold", "0", str(source),
        ],
        check=True,
    )
    keyframes = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-skip_frame", "nokey",
        "-show_frames", "-show_entries", "frame=pts_time", "-of", "json", str(source),
    ]))["frames"]
    assert len(keyframes) == 1
    assert float(keyframes[0]["pts_time"]) == 0

    chunking._ffmpeg_extract(source, target, 1.25, 1.75)

    assert chunking._duration(target) == pytest.approx(0.5, abs=1 / 24)
    streams = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(target),
    ]))["streams"]
    assert all(float(stream["start_time"]) == pytest.approx(0, abs=0.001) for stream in streams)
    assert [stream["codec_type"] for stream in streams] == (["video", "audio"] if with_audio else ["video"])
    pixels = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(target), "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    assert len(pixels) // (64 * 64 * 3) == 12
    assert all(red > 240 and green < 15 and blue < 15 for red, green, blue in zip(
        pixels[0::3], pixels[1::3], pixels[2::3], strict=True,
    ))
