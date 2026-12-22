"""A local web page for looking at compared episodes side by side."""

from __future__ import annotations

import json
import threading
import uuid
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import av
import numpy as np

from lerobot_diff.compare import Report, video_rows
from lerobot_diff.source import Dataset, EpisodeMeta

HOST = "127.0.0.1"
MAX_WIDTH = 640


class Pages:
    """What the server can answer. Episode numbers are A's, on both sides."""

    def __init__(self, report: Report):
        self.report = report
        self.pairs = {a.index: (a, b) for a, b in report.inspected}
        self.html = files("lerobot_diff").joinpath("viewer.html").read_bytes()
        self.run = uuid.uuid4().hex[:8]  # lets the browser cache frames, but only for this run
        self._locks: dict[tuple[Any, ...], threading.Lock] = {}
        self._guard = threading.Lock()
        self._pictures = lru_cache(maxsize=16)(self._decode)

    def _side(self, side: str, episode: int) -> tuple[Dataset, EpisodeMeta]:
        pair = self.pairs[episode]
        return (self.report.a, pair[0]) if side == "a" else (self.report.b, pair[1])

    def summary(self) -> dict[str, Any]:
        return self.report.as_dict() | {
            "cameras": self.report.cameras,
            "signals": self.report.signals,
            "run": self.run,
        }

    def episode(self, episode: int) -> dict[str, Any]:
        out: dict[str, Any] = {"path": self.report.alignment[episode], "names": {}}
        for side in "ab":
            data, meta = self._side(side, episode)
            loaded = data.load(meta)
            out[side] = {"episode": meta.index, "timestamp": _plain(loaded.timestamp)}
            for name in self.report.signals:
                if name in loaded.columns:
                    out[side][name] = _plain(loaded.columns[name])
                    out["names"].setdefault(name, _dimension_names(data.features[name]))
            out[side]["task"] = next((t for t in loaded.text["task"] if t), "")
        return out

    def frame(self, side: str, episode: int, row: int, camera: str) -> bytes:
        if camera not in self.report.cameras or side not in ("a", "b"):
            raise KeyError(camera)
        key = (side, episode, camera)
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:  # the first request decodes the whole episode; the others wait for it
            pictures, rows = self._pictures(*key)
        return pictures[int(rows[row])]

    def _decode(self, side: str, episode: int, camera: str) -> tuple[list[bytes], np.ndarray]:
        data, meta = self._side(side, episode)
        pictures = [_jpeg(f) for f in data.frames(meta, camera)]
        return pictures, video_rows(data.load(meta), len(pictures), data.fps)


def _jpeg(frame: av.VideoFrame) -> bytes:
    width = min(frame.width, MAX_WIDTH) // 2 * 2
    height = round(frame.height * width / frame.width) // 2 * 2
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width, codec.height, codec.pix_fmt = width, height, "yuvj420p"
    codec.time_base = frame.time_base
    codec.options = {"qmin": "3", "qmax": "3"}
    small = frame.reformat(width=width, height=height, format="yuvj420p")
    small.pts = 0
    return b"".join(bytes(p) for p in [*codec.encode(small), *codec.encode(None)])


def _plain(values: np.ndarray) -> Any:
    """Lists for JSON, which has no NaN."""
    boxed = values.astype(object)
    boxed[~np.isfinite(values)] = None
    return boxed.tolist()


def _dimension_names(feature: dict[str, Any]) -> list[str]:
    size = int(np.prod(feature["shape"]))
    names = feature.get("names")
    if isinstance(names, dict):
        names = next(iter(names.values()), None)
    if isinstance(names, list) and len(names) == size:
        return [str(n) for n in names]
    return [f"dim {i}" for i in range(size)]


def _handler(pages: Pages) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            # Other sites must not be able to read a private dataset through a renamed host.
            if (self.headers.get("Host") or "").rsplit(":", 1)[0] not in (HOST, "localhost"):
                return self._send(403, "text/plain", b"forbidden")
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            try:
                match parts:
                    case [""]:
                        self._send(200, "text/html; charset=utf-8", pages.html)
                    case ["api", "report"]:
                        self._json(pages.summary())
                    case ["api", "episodes", episode]:
                        self._json(pages.episode(int(episode)))
                    case ["api", "frame", side, episode, row]:
                        camera = parse_qs(url.query).get("camera", [""])[0]
                        picture = pages.frame(side, int(episode), int(row), camera)
                        self._send(200, "image/jpeg", picture, cache="max-age=86400")
                    case _:
                        self._send(404, "text/plain", b"not found")
            except (KeyError, IndexError, ValueError):
                self._send(404, "text/plain", b"not found")
            except (BrokenPipeError, ConnectionResetError):
                pass  # the browser moved on to another frame
            except Exception as e:
                self._send(500, "text/plain", f"{type(e).__name__}: {e}".encode())

        def _json(self, value: Any) -> None:
            self._send(200, "application/json", json.dumps(value).encode())

        def _send(self, status: int, kind: str, body: bytes, cache: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


def serve(report: Report, port: int, open_browser: bool) -> None:
    server = ThreadingHTTPServer((HOST, port), _handler(Pages(report)))
    server.daemon_threads = True
    url = f"http://{HOST}:{server.server_address[1]}"
    print(f"\nViewer: {url}  (Ctrl-C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
