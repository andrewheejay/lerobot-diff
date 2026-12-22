"""Copy a local LeRobot v3.0 dataset and damage known episodes, to see that lerobot-diff finds them.

usage: uv run python scripts/inject_defects.py SOURCE TARGET
Needs at least 9 episodes of 150+ frames. The first camera is re-encoded, so this takes a while.
"""

import shutil
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot_diff.source import Dataset


def main(source: Path, target: Path) -> None:
    if target.exists():
        sys.exit(f"{target} already exists")
    data = Dataset(str(source))
    if not data.v3 or len(data.episodes) < 9:
        sys.exit("needs a v3.0 dataset with at least 9 episodes")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(".cache"))
    files = {e.row["data/file_index"] for e in data.episodes[:9]}
    if len(files) != 1:
        sys.exit("needs the first 9 episodes in one data file")

    path = target / data._path("data_path", data.episodes[0])
    table = pq.read_table(path)
    rows = {
        e.index: np.flatnonzero(np.asarray(table["episode_index"]) == e.index)
        for e in data.episodes
    }
    e = [ep.index for ep in data.episodes]
    action, state = (np.stack(table[c].to_pylist()) for c in ("action", "observation.state"))
    clock = np.array(table["timestamp"].to_pylist(), dtype=np.float32)

    action[rows[e[2]]] = action[rows[e[2]]][np.maximum(np.arange(len(rows[e[2]])) - 5, 0)]
    print(f"episode {e[2]}: action delayed by 5 frames")
    clock[rows[e[3]][80:]] += 0.2
    print(f"episode {e[3]}: clock jumps by 0.2 s at frame 80")
    state[rows[e[4]][60:100]] = state[rows[e[4]][60]]
    print(f"episode {e[4]}: observation.state stuck in frames 60-99")
    dropped = rows[e[5]][70:82]
    print(f"episode {e[5]}: 12 rows dropped at frame 70, timestamps kept")

    for name, values in (("action", action), ("observation.state", state), ("timestamp", clock)):
        at = table.schema.get_field_index(name)
        kind = table.schema.field(name).type
        table = table.set_column(at, table.schema.field(name), pa.array(list(values), kind))
    pq.write_table(table.take(np.setdiff1d(np.arange(len(table)), dropped)), path)

    meta = target / data._episode_files()[0]
    episodes = pq.read_table(meta)
    lengths = np.array(episodes["length"].to_pylist())
    lengths[np.asarray(episodes["episode_index"]) == e[5]] -= len(dropped)
    at = episodes.schema.get_field_index("length")
    episodes = episodes.set_column(at, "length", pa.array(lengths))

    # Wrong offsets into the shared video file, as a faulty conversion would write them.
    other = data.cameras[-1]
    column = f"videos/{other}/from_timestamp"
    begins = {ep.index: ep.row[column] for ep in data.episodes}
    moved = {e[6]: begins[e[6]] - 4 / data.fps, e[7]: begins[e[8]]}
    for name, extra in ((column, 0), (f"videos/{other}/to_timestamp", 1)):
        at = episodes.schema.get_field_index(name)
        values = episodes[name].to_pylist()
        for ep in data.episodes[6:8]:
            row = episodes["episode_index"].to_pylist().index(ep.index)
            values[row] = moved[ep.index] + extra * ep.length / data.fps
        episodes = episodes.set_column(at, name, pa.array(values, episodes.schema.field(name).type))
    pq.write_table(episodes, meta)
    print(f"episode {e[6]}: {other} runs 4 frames late")
    print(f"episode {e[7]}: {other} shows episode {e[8]}")

    camera = data.cameras[0]
    first = round(data.episodes[1].row[f"videos/{camera}/from_timestamp"] * data.fps) + 60
    freeze_video(target / data._path("video_path", data.episodes[1], camera), first, 40, data.fps)
    print(f"episode {e[1]}: {camera} frozen in frames 60-99, robot data untouched")


def freeze_video(path: Path, first: int, count: int, fps: float) -> None:
    fresh = path.with_suffix(".new.mp4")
    with av.open(str(path)) as old, av.open(str(fresh), "w") as new:
        size = old.streams.video[0].codec_context
        # The encoder settings that LeRobot records with.
        stream = new.add_stream(
            "libsvtav1", rate=round(fps), options={"crf": "30", "g": "2", "preset": "10"}
        )
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = size.width, size.height, "yuv420p"
        held = None
        for i, frame in enumerate(old.decode(video=0)):
            if i == first:
                held = frame.to_ndarray()
            if held is not None and first <= i < first + count:
                frame = av.VideoFrame.from_ndarray(held, format=frame.format.name)
            frame.pts, frame.time_base = i, 1 / stream.codec_context.framerate
            new.mux(stream.encode(frame))
        new.mux(stream.encode())
    fresh.replace(path)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
