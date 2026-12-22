"""Writes tiny, valid LeRobot datasets (v2.1 or v3.0) that tests can then damage.

Three joints with very different ranges (about 200, 80 and 1 units), like two arm joints
and a gripper. State follows a smooth path; action is the same path 2 frames ahead.
Each video frame shows its episode (background brightness) and its frame number (bar position).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 30
CAMERA = "observation.images.top"
RANGES = np.array([200.0, 80.0, 1.0])


@dataclass
class Episode:
    action: np.ndarray  # (frames, 3)
    state: np.ndarray | None
    timestamp: np.ndarray
    video: np.ndarray | None = None  # (frames, 96, 96) grey
    task: str = "pick up the cube"
    subtasks: list[tuple[float, str]] | None = None  # (start time, text)

    def __len__(self):
        return len(self.timestamp)

    def drop(self, start, count):
        """Remove rows; the surviving rows keep their original timestamps."""
        keep = np.r_[0:start, start + count : len(self)]
        self.action, self.timestamp = self.action[keep], self.timestamp[keep]
        self.state = self.state[keep]


def path(episode, t):
    """Smooth, non-repeating joint positions at frame numbers t."""
    t = np.asarray(t, dtype=float)[:, None] / FPS
    phase = episode * 1.7 + np.arange(3)
    wave = np.sin(2 * np.pi * 0.41 * t + phase) + 0.6 * np.sin(2 * np.pi * 0.97 * t + 2 * phase)
    return wave / 3.2 * RANGES


def make_episodes(n=3, video=False):
    episodes = []
    for i in range(n):
        t = np.arange(80 + 7 * i)
        frames = None
        if video:
            frames = np.full((len(t), 96, 96), 40 + 50 * i, np.uint8)
            for k in t:
                frames[k, 32:, k % 88 : k % 88 + 8] = 250
        episodes.append(Episode(path(i, t + 2), path(i, t), t / FPS, frames))
    return episodes


def write(root, episodes, version="v3.0", fps=FPS, crf=18, first_task_index=0):
    root = Path(root)
    v3 = version == "v3.0"
    tasks = {}
    for ep in episodes:
        tasks.setdefault(ep.task, first_task_index + len(tasks))
    tables, rows, start = [], [], 0
    for i, ep in enumerate(episodes):
        tables.append(_table(i, ep, start, tasks[ep.task]))
        rows.append({"episode_index": i, "tasks": [ep.task], "length": len(ep)})
        if v3:
            rows[-1] |= {"data/chunk_index": 0, "data/file_index": 0}
            rows[-1] |= {"dataset_from_index": start, "dataset_to_index": start + len(ep)}
            if ep.video is not None:
                v = f"videos/{CAMERA}/"
                rows[-1] |= {v + "chunk_index": 0, v + "file_index": 0}
                rows[-1] |= {v + "from_timestamp": start / fps}
                rows[-1] |= {v + "to_timestamp": (start + len(ep)) / fps}
        start += len(ep)

    joined = pa.concat_tables(tables, promote_options="default")  # unlabelled episodes get nulls
    if v3:  # many episodes per file
        data_path = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        video_path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        _parquet(root / "data/chunk-000/file-000.parquet", joined)
        _parquet(root / "meta/episodes/chunk-000/file-000.parquet", pa.Table.from_pylist(rows))
        names = {"task_index": list(tasks.values()), "task": list(tasks)}
        _parquet(root / "meta/tasks.parquet", pa.table(names))
        if episodes[0].video is not None:
            frames = np.concatenate([ep.video for ep in episodes])
            _mp4(root / f"videos/{CAMERA}/chunk-000/file-000.mp4", frames, fps, crf)
    else:  # one file per episode
        data_path = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        video_path = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        for i, (ep, table) in enumerate(zip(episodes, tables, strict=True)):
            _parquet(root / f"data/chunk-000/episode_{i:06d}.parquet", table)
            if ep.video is not None:
                _mp4(root / f"videos/chunk-000/{CAMERA}/episode_{i:06d}.mp4", ep.video, fps, crf)
        _jsonl(root / "meta/episodes.jsonl", rows)
        named = [{"task_index": i, "task": t} for t, i in tasks.items()]
        _jsonl(root / "meta/tasks.jsonl", named)

    features = {}
    for field in joined.schema:
        vector = field.name in ("action", "observation.state")
        width = field.type.list_size if vector else 1
        dtype = "float32" if vector or field.name == "timestamp" else "int64"
        if field.name.startswith("language_"):
            dtype = "language"
        features[field.name] = {"dtype": dtype, "shape": [width], "names": None}
    if episodes[0].video is not None:
        features[CAMERA] = {"dtype": "video", "shape": [96, 96, 3]}
        features[CAMERA] |= {"names": ["height", "width", "channels"], "info": {"video.fps": fps}}
    info = {"codebase_version": version, "robot_type": "test", "fps": fps, "chunks_size": 1000}
    info |= {"total_episodes": len(episodes), "total_frames": start, "total_tasks": len(tasks)}
    info |= {"splits": {"train": f"0:{len(episodes)}"}, "features": features}
    info |= {"data_path": data_path, "video_path": video_path}
    (root / "meta/info.json").write_text(json.dumps(info))
    return root


def _table(index, ep, start, task_index):
    n = len(ep)
    floats = {"action": ep.action, "observation.state": ep.state}
    columns = {
        name: pa.array(list(x.astype(np.float32)), pa.list_(pa.float32(), x.shape[1]))
        for name, x in floats.items()
        if x is not None
    }
    columns |= {
        "timestamp": pa.array(ep.timestamp, pa.float32()),
        "frame_index": pa.array(range(n), pa.int64()),
        "episode_index": pa.array([index] * n, pa.int64()),
        "index": pa.array(range(start, start + n), pa.int64()),
        "task_index": pa.array([task_index] * n, pa.int64()),
    }
    if ep.subtasks is not None:
        text = pa.string()
        fields = {"role": text, "content": text, "style": text, "timestamp": pa.float32()}
        fields |= {"camera": text, "tool_calls": pa.list_(text)}
        row = [
            {"role": "assistant", "content": c, "style": "subtask", "timestamp": t}
            for t, c in ep.subtasks
        ]
        columns["language_persistent"] = pa.array([row] * n, pa.list_(pa.struct(fields)))
    return pa.table(columns)


def _parquet(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _mp4(path, frames, fps, crf):
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps, options={"crf": str(crf)})
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 96, 96, "yuv420p"
        for grey in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(grey, format="gray")))
        out.mux(stream.encode())
