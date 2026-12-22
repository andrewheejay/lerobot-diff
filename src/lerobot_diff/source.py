"""Read LeRobot v2.x and v3.x datasets from a folder or the Hub, fetching only what is asked for."""

from __future__ import annotations

import contextlib
import io
import json
import re
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote

import av
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SMALL_FILE = 8 * 2**20  # below this, one whole-file request beats several range requests
HUB_ID = re.compile(r"[\w.-]+/[\w.-]+(@[^#]+)?")
BOOKKEEPING = {"timestamp", "frame_index", "episode_index", "index", "task_index", "subtask_index"}


class DatasetError(Exception):
    """The dataset cannot be read, so no comparison is possible."""


@dataclass
class EpisodeMeta:
    index: int
    length: int
    tasks: list[str]
    row: dict[str, Any] = field(repr=False)


@dataclass
class EpisodeData:
    """One episode's non-image columns."""

    columns: dict[str, np.ndarray]  # numeric: (frames, dims), float64
    timestamp: np.ndarray
    frame_index: np.ndarray | None
    text: dict[str, list[Any]]  # annotation columns, one entry per frame
    skipped: list[str]  # columns of a kind that cannot be compared

    def __len__(self) -> int:
        return len(self.timestamp)


class Dataset:
    def __init__(self, spec: str):
        """spec: folder or Hub id, then optional @revision (Hub only) and #split or #start:stop."""
        self.spec = spec
        base, _, split = (spec, "", "") if Path(spec).exists() else spec.partition("#")
        self.is_hub = not Path(base).exists()
        if self.is_hub:
            if not HUB_ID.fullmatch(base) or base.startswith("."):
                raise DatasetError(f"{spec}: no such folder, and not a Hugging Face dataset id")
            from huggingface_hub import HfFileSystem

            repo, _, revision = base.partition("@")
            self.root = f"datasets/{repo}" + (f"@{quote(revision, safe='')}" if revision else "")
            self.fs: Any = HfFileSystem()
        else:
            self.root = str(Path(base))
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._row_groups = lru_cache(maxsize=4 if not self.is_hub else 32)(self._read_row_group)
        self._parquet_file = lru_cache(maxsize=64)(self._open_parquet)

        try:
            self.info = json.loads(self._bytes("meta/info.json"))
            self.version = str(self.info["codebase_version"])
            self.fps = float(self.info["fps"])
            self.features: dict[str, dict[str, Any]] = self.info["features"]
        except Exception as e:
            raise DatasetError(f"{spec}: cannot read meta/info.json ({_brief(e)})") from e
        if not self.version.startswith(("v2.", "v3.")):
            raise DatasetError(
                f"{spec}: LeRobot {self.version} is not supported (need v2.x or v3.x)"
            )
        self.v3 = self.version.startswith("v3.")
        self.cameras = [k for k, f in self.features.items() if f["dtype"] in ("video", "image")]
        try:
            self.task_names = self._names("tasks", "task")
            self.subtask_names: dict[int, str] = {}
            if "subtask_index" in self.features:
                with contextlib.suppress(FileNotFoundError):  # optional file
                    self.subtask_names = self._names("subtasks", "subtask")
            self.episodes = self._episode_meta()
        except Exception as e:
            raise DatasetError(f"{spec}: cannot read episode metadata ({_brief(e)})") from e
        if split:
            self._select(split)
        if not self.episodes:
            raise DatasetError(f"{spec}: has no episodes")

    # -- files -----------------------------------------------------------------------------

    def _lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def open(self, path: str) -> Any:
        if not self.is_hub:
            return open(f"{self.root}/{path}", "rb")
        full = f"{self.root}/{path}"
        if self.fs.info(full)["size"] <= SMALL_FILE:
            return io.BytesIO(self.fs.cat_file(full))
        return self.fs.open(full, block_size=2**20)

    def _bytes(self, path: str) -> bytes:
        with self.open(path) as f:
            data: bytes = f.read()
        return data

    def _glob(self, pattern: str) -> list[str]:
        if self.is_hub:
            found = self.fs.glob(f"{self.root}/{pattern}")
            prefix = len(self.root) + 1
            return sorted(p[prefix:] for p in found)
        return sorted(str(p.relative_to(self.root)) for p in Path(self.root).glob(pattern))

    def _open_parquet(self, path: str) -> pq.ParquetFile:
        return pq.ParquetFile(self.open(path), pre_buffer=True)

    # -- metadata --------------------------------------------------------------------------

    def _names(self, stem: str, column: str) -> dict[int, str]:
        """index -> text. v3.0 stores the text as an unnamed pandas index in older files."""
        if self.v3:
            table = pq.read_table(io.BytesIO(self._bytes(f"meta/{stem}.parquet")))
            index = f"{column}_index"
            text = next(c for c in table.column_names if c != index)
            text = column if column in table.column_names else text
            pairs = zip(table[index].to_pylist(), table[text].to_pylist(), strict=True)
            return dict(pairs)
        lines = self._bytes(f"meta/{stem}.jsonl").splitlines()
        return {r[f"{column}_index"]: r[column] for r in map(json.loads, filter(None, lines))}

    def _episode_files(self) -> list[str]:
        files = self._glob("meta/episodes/**/*.parquet")
        if not files:
            raise FileNotFoundError("meta/episodes/")
        return files

    def _episode_meta(self) -> list[EpisodeMeta]:
        if self.v3:
            rows = []
            for path in self._episode_files():
                f = self._parquet_file(path)
                # Per-episode stats dominate these files (0.7 GB for DROID), so leave them out.
                names = [n for n in f.schema_arrow.names if not n.startswith(("stats/", "meta/"))]
                rows += f.read(columns=names).to_pylist()
        else:
            lines = self._bytes("meta/episodes.jsonl").splitlines()
            rows = [json.loads(line) for line in lines if line]
        rows.sort(key=lambda r: r["episode_index"])
        return [
            EpisodeMeta(r["episode_index"], r["length"], list(r.get("tasks") or []), r)
            for r in rows
        ]

    def _select(self, split: str) -> None:
        bounds = self.info.get("splits", {}).get(split, split)
        match = re.fullmatch(r"(\d*):(\d*)", bounds)
        if not match:
            known = ", ".join(self.info.get("splits", {})) or "none"
            raise DatasetError(f"{self.spec}: no split {split!r} (known: {known}; or use 0:50)")
        low = int(match[1] or 0)
        high = int(match[2]) if match[2] else float("inf")
        self.episodes = [e for e in self.episodes if low <= e.index < high]

    def signatures(self, signals: list[str]) -> np.ndarray | None:
        """(episodes, numbers): mean and spread of each signal, which survive renumbering."""
        names = [f"{s}/{k}" for s in signals for k in ("mean", "std")]
        found: dict[int, np.ndarray] = {}
        try:
            if self.v3:
                columns = ["episode_index", *(f"stats/{n}" for n in names)]
                for path in self._episode_files():
                    for r in self._parquet_file(path).read(columns=columns).to_pylist():
                        found[r["episode_index"]] = _joined([r[c] for c in columns[1:]])
            else:
                for line in self._bytes("meta/episodes_stats.jsonl").splitlines():
                    r = json.loads(line)
                    values = [r["stats"][s][k] for s in signals for k in ("mean", "std")]
                    found[r["episode_index"]] = _joined(values)
            return np.stack([found[e.index] for e in self.episodes])
        except Exception:  # these stats are optional
            if self.is_hub or not signals:
                return None
        rows = []
        for e in self.episodes:
            try:
                columns_ = self.load(e).columns
                values = [f(columns_[s], axis=0) for s in signals for f in (np.mean, np.std)]
                rows.append(_joined(values))
            except (DatasetError, KeyError):
                rows.append(np.empty(0))
        width = max(len(r) for r in rows)
        return np.stack([r if len(r) == width else np.full(width, np.nan) for r in rows])

    def ranges(self, feature: str) -> np.ndarray | None:
        """max - min of every dimension over the whole dataset, if meta/stats.json has it."""
        try:
            stats = json.loads(self._bytes("meta/stats.json"))[feature]
            high, low = (np.ravel(np.asarray(stats[k], float)) for k in ("max", "min"))
            return np.asarray(high - low)
        except Exception:  # optional file
            return None

    # -- frames ----------------------------------------------------------------------------

    def _path(self, template: str, ep: EpisodeMeta, video_key: str = "") -> str:
        where = f"videos/{video_key}/" if video_key else "data/"
        return str(self.info[template]).format(
            episode_index=ep.index,
            episode_chunk=ep.index // int(self.info.get("chunks_size", 1000)),
            video_key=video_key,
            chunk_index=ep.row.get(where + "chunk_index"),
            file_index=ep.row.get(where + "file_index"),
        )

    def _read_row_group(self, path: str, group: int, columns: tuple[str, ...]) -> pa.Table:
        return self._parquet_file(path).read_row_group(group, columns=list(columns))

    def _table(self, ep: EpisodeMeta, want: list[str] | None) -> pa.Table:
        """This episode's rows; want=None means every column that is not an image."""
        path = self._path("data_path", ep)
        with self._lock(path):
            f = self._parquet_file(path)
            names = f.schema_arrow.names
            columns = [n for n in names if (n not in self.cameras if want is None else n in want)]
            columns = list(dict.fromkeys([*columns, "episode_index"]))
            position = f.schema.names.index("episode_index")
            parts = []
            for g in range(f.num_row_groups):
                at = [
                    f.metadata.row_group(g).column(c)
                    for c in range(f.metadata.num_columns)
                    if f.metadata.row_group(g).column(c).path_in_schema == "episode_index"
                ]
                stats = at[0].statistics if at and position >= 0 else None
                if stats and stats.has_min_max and not stats.min <= ep.index <= stats.max:
                    continue
                table = self._row_groups(path, g, tuple(columns))
                parts.append(table.filter(pc.equal(table["episode_index"], ep.index)))
        if not parts or sum(map(len, parts)) == 0:
            raise DatasetError(f"{self.spec}: episode {ep.index} has no rows in {path}")
        return pa.concat_tables(parts)

    def load(self, ep: EpisodeMeta) -> EpisodeData:
        try:
            table = self._table(ep, None)
            columns: dict[str, np.ndarray] = {}
            text: dict[str, list[Any]] = {}
            skipped: list[str] = []
            for name in table.column_names:
                kind = table.schema.field(name).type
                if name in BOOKKEEPING:
                    continue
                leaf = kind
                while pa.types.is_nested(leaf) and hasattr(leaf, "value_type"):
                    leaf = leaf.value_type
                number = pa.types.is_integer(leaf) or pa.types.is_floating(leaf)
                if number or pa.types.is_boolean(leaf):
                    columns[name] = _matrix(table[name])
                elif "string" in str(kind):  # text, lists of text, or language_* rows
                    text[name] = table[name].to_pylist()
                else:
                    skipped.append(name)
            tasks = [self.task_names.get(i) or "" for i in table["task_index"].to_pylist()]
            text["task"] = tasks
            if "subtask_index" in table.column_names:
                indices = table["subtask_index"].to_pylist()
                if self.subtask_names:
                    text["subtask"] = [self.subtask_names.get(i) or "" for i in indices]
                else:  # no meta/subtasks.parquet: the bare numbers are all there is
                    text["subtask_index"] = ["" if i is None else f"#{i}" for i in indices]
            index = table["frame_index"] if "frame_index" in table.column_names else None
            frame_index = None if index is None else _matrix(index)[:, 0]
            return EpisodeData(
                columns, _matrix(table["timestamp"])[:, 0], frame_index, text, skipped
            )
        except DatasetError:
            raise
        except Exception as e:
            where = self._path("data_path", ep)
            raise DatasetError(
                f"{self.spec}: cannot read episode {ep.index} from {where} ({_brief(e)})"
            ) from e

    def frames(self, ep: EpisodeMeta, camera: str) -> Iterator[av.VideoFrame]:
        """Decode one episode of one camera in order. v3.0 packs many episodes into one file."""
        if self.features[camera]["dtype"] == "image":
            for cell in self._table(ep, [camera])[camera].to_pylist():
                data = cell["bytes"] or self._bytes(cell["path"])
                with av.open(io.BytesIO(data), "r") as image:
                    yield next(image.decode(video=0))
            return
        start = float(ep.row.get(f"videos/{camera}/from_timestamp") or 0.0)
        stop = ep.row.get(f"videos/{camera}/to_timestamp")
        half = 0.5 / self.fps
        with (
            self.open(self._path("video_path", ep, camera)) as f,
            av.open(f, "r") as video,
        ):
            stream = video.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            base = stream.time_base
            if start and base:
                video.seek(int(max(start - half, 0) / base), stream=stream)
            for frame in video.decode(stream):
                t = frame.time or 0.0
                if t < start - half:
                    continue
                if stop is not None and t >= float(stop) - half:
                    break
                yield frame


def _matrix(column: pa.ChunkedArray) -> np.ndarray:
    """(frames, dims). Nulls and infinities become NaN: neither is a usable value."""
    array = column.combine_chunks()
    n = len(array)
    if array.null_count and pa.types.is_nested(array.type):
        cells = array.to_pylist()
        width = max((np.size(c) for c in cells if c is not None), default=1)
        empty = [np.nan] * width
        values = np.array([empty if c is None else np.ravel(c) for c in cells], dtype=np.float64)
    else:
        while pa.types.is_nested(array.type):
            array = array.flatten()
        if pa.types.is_boolean(array.type):
            array = array.cast(pa.int8())
        values = np.array(array.to_numpy(zero_copy_only=False), dtype=np.float64)
    values = values.reshape(n, -1)
    values[~np.isfinite(values)] = np.nan
    return values


def _joined(vectors: list[Any]) -> np.ndarray:
    return np.concatenate([np.ravel(np.asarray(v, float)) for v in vectors])


def is_connection_problem(e: BaseException, data: Dataset) -> bool:
    """The Hub could not be reached, which says nothing about the dataset."""
    cause = e.__cause__ or e
    if not data.is_hub or isinstance(cause, FileNotFoundError):
        return False
    return isinstance(cause, OSError) or type(cause).__module__.split(".")[0] in (
        "httpx",
        "httpcore",
        "requests",
    )


def _brief(e: Exception) -> str:
    lines = str(e).strip().splitlines()
    return f"{type(e).__name__}: {lines[0] if lines else ''}"[:300]
