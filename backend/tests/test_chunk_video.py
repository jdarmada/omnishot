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
        (4, [(0, 3), (3, 4)]),
        (6, [(0, 3), (3, 6)]),
        (7, [(0, 3), (3, 4), (4, 7)]),
        (9, [(0, 3), (3, 6), (6, 9)]),
        (12, [(0, 3), (4.5, 7.5), (9, 12)]),
        (30, [(0, 3), (13.5, 16.5), (27, 30)]),
    ],
)
def test_scene_windows(start, duration, expected):
    windows = chunking.scene_windows(start, start + duration)
    assert windows == [(start + a, start + b) for a, b in expected]
    assert 1 <= len(windows) <= 3
    assert all(start <= a < b <= start + duration and b - a <= 3 for a, b in windows)
    assert all(left[1] <= right[0] for left, right in zip(windows, windows[1:], strict=False))
    if duration <= 9:
        assert sum(b - a for a, b in windows) == pytest.approx(duration)
        assert all(left[1] == right[0] for left, right in zip(windows, windows[1:], strict=False))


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
    fingerprint = chunking._source_fingerprint(source)
    output = tmp_path / "chunks"

    chunks = chunking.chunk_video(source, output)

    expected = [(0, 0, 10, 13), (0, 1, 13, 14), (0, 2, 14, 17), (2, 0, 20, 23), (2, 1, 23, 24)]
    assert output.is_dir()
    assert chunking.CHUNKING_VERSION == "scene-windows-v1"
    assert len(chunks) == len(expected)
    for chunk, (scene, window, start, end), call in zip(chunks, expected, extract.call_args_list, strict=True):
        expected_id = f"sample__scene-windows-v1__{fingerprint}__{scene:03d}__{window:02d}"
        assert chunk.clip_id == "sample"
        assert chunk.chunk_id == expected_id
        assert chunk.path == output / f"{expected_id}.mp4"
        assert (chunk.start_sec, chunk.end_sec, chunk.duration) == (start, end, end - start)
        assert chunk.strategy == "scene-windows-v1"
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
    fingerprint = chunking._source_fingerprint(source)

    chunks = chunking.chunk_video(source, tmp_path / "chunks")

    assert [(c.start_sec, c.end_sec) for c in chunks] == [(0, 3), (3, 4), (4, 7)]
    assert [c.chunk_id for c in chunks] == [
        f"fallback__scene-windows-v1__{fingerprint}__000__{i:02d}" for i in range(3)
    ]
    duration.assert_called_once_with(source)
    assert extract.call_count == 3


def test_chunk_ids_track_source_stat_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(chunking, "detect", Mock(return_value=[(_timecode(0), _timecode(1.5))]))
    monkeypatch.setattr(chunking, "_frame_rate", Mock(return_value=24.0))
    monkeypatch.setattr(chunking, "_ffmpeg_extract", Mock())
    source = tmp_path / "source.mp4"
    source.write_bytes(b"initial")
    output = tmp_path / "chunks"
    original = chunking.chunk_video(source, output)[0].chunk_id
    assert chunking.chunk_video(source, output)[0].chunk_id == original
    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    modified_time = chunking.chunk_video(source, output)[0].chunk_id
    assert modified_time != original
    source.write_bytes(b"changed size")
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert chunking.chunk_video(source, output)[0].chunk_id != modified_time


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

    assert [(c.start_sec, c.end_sec) for c in chunks] == [(0, 3)]
    for chunk in chunks:
        streams = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_streams", "-of", "json", str(chunk.path),
        ]))["streams"]
        assert len(streams) == 1
        assert streams[0]["codec_type"] == "video"
        assert int(streams[0]["nb_read_frames"]) == 90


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
