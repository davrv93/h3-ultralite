"""Remote weight access over HTTP Range requests.

Pieces:
- ``Traffic``: process-wide byte accounting with an optional hard budget.
- ``BlockCache``: on-disk LRU cache of fixed-size blocks of remote files (2/4/8 GB, configurable).
- ``RemoteFile``: random-access reads of one remote file, through the cache when one is given,
  with parallel block fetches and asynchronous prefetch (double buffering).
- ``RemoteSafetensors``: header-only parsing and selective tensor reads of a remote .safetensors.

Nothing here downloads a whole file unless the caller asks for every byte of it.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

UA = "h3-ultralite/0.1"
BLOCK = 8 << 20  # 8 MiB cache blocks


class BudgetExceeded(RuntimeError):
    pass


class Traffic:
    """Counts bytes received from the network. A budget turns overruns into an exception."""

    def __init__(self):
        self.lock = threading.Lock()
        self.bytes = 0
        self.requests = 0
        self.budget: int | None = None
        self.started = time.time()

    def charge(self, n: int) -> None:
        with self.lock:
            if self.budget is not None and self.bytes + n > self.budget:
                raise BudgetExceeded(
                    f"network budget exceeded: {self.bytes + n} > {self.budget} bytes; raise it explicitly"
                )
            self.bytes += n
            self.requests += 1

    def snapshot(self) -> dict:
        with self.lock:
            dt = max(time.time() - self.started, 1e-6)
            return {"bytes": self.bytes, "requests": self.requests, "budget": self.budget,
                    "avg_mb_s": self.bytes / dt / 1e6}


TRAFFIC = Traffic()


def http_range(url: str, start: int, end_inclusive: int, retries: int = 5, timeout: float = 60.0) -> bytes:
    n = end_inclusive - start + 1
    TRAFFIC.charge(n)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Range": f"bytes={start}-{end_inclusive}"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status not in (200, 206):
                    raise IOError(f"HTTP {r.status} for {url}")
                data = r.read()
            if r.status == 200 and len(data) != n:  # server ignored Range: keep only the slice
                data = data[start:start + n]
            if len(data) != n:
                raise IOError(f"short read {len(data)} != {n}")
            return data
        except (urllib.error.URLError, IOError, TimeoutError) as e:  # noqa: PERF203
            last = e
            time.sleep(min(2 ** attempt, 20))
    raise IOError(f"range {start}-{end_inclusive} of {url} failed: {last}")


def http_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        linked = r.headers.get("X-Linked-Size")
        return int(linked or r.headers["Content-Length"])


class BlockCache:
    """LRU of 8 MiB blocks stored as files; survives restarts through an index file."""

    def __init__(self, root: str | Path, max_bytes: int):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self.lock = threading.Lock()
        self.lru: OrderedDict[str, int] = OrderedDict()
        self.size = 0
        self.hits = self.misses = self.evictions = 0
        idx = self.root / "index.json"
        if idx.exists():
            try:
                for key, n in json.loads(idx.read_text()):
                    if (self.root / key).exists():
                        self.lru[key] = n
                        self.size += n
            except Exception:
                pass
        for f in self.root.glob("*.blk"):  # blocks written before a crash but not yet indexed
            if f.name not in self.lru:
                n = f.stat().st_size
                self.lru[f.name] = n
                self.size += n
        for f in self.root.glob("*.tmp"):
            f.unlink(missing_ok=True)
        self._evict()

    @staticmethod
    def key(url: str, block: int) -> str:
        return hashlib.sha1(url.encode()).hexdigest()[:16] + f"-{block:06d}.blk"

    def get(self, key: str) -> bytes | None:
        with self.lock:
            if key in self.lru:
                self.lru.move_to_end(key)
                self.hits += 1
                p = self.root / key
            else:
                self.misses += 1
                return None
        try:
            return p.read_bytes()
        except FileNotFoundError:
            with self.lock:
                self.size -= self.lru.pop(key, 0)
            return None

    def put(self, key: str, data: bytes) -> None:
        if len(data) > self.max_bytes:
            return
        tmp = self.root / (key + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, self.root / key)
        with self.lock:
            if key in self.lru:
                self.size -= self.lru[key]
            self.lru[key] = len(data)
            self.size += len(data)
            self._evict()

    def _evict(self) -> None:
        while self.size > self.max_bytes and self.lru:
            key, n = self.lru.popitem(last=False)
            self.size -= n
            self.evictions += 1
            try:
                (self.root / key).unlink()
            except FileNotFoundError:
                pass

    def flush(self) -> None:
        with self.lock:
            (self.root / "index.json").write_text(json.dumps(list(self.lru.items())))

    def stats(self) -> dict:
        with self.lock:
            total = self.hits + self.misses
            return {"bytes": self.size, "max_bytes": self.max_bytes, "blocks": len(self.lru), "hits": self.hits,
                    "misses": self.misses, "evictions": self.evictions,
                    "hit_rate": (self.hits / total) if total else None}


class RemoteFile:
    """Random access to a remote file. Reads are split into 8 MiB blocks fetched in parallel."""

    _pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="h3ul-range")

    def __init__(self, url: str, cache: BlockCache | None = None, size: int | None = None):
        self.url = url
        self.cache = cache
        self.size = size if size is not None else http_size(url)
        self._inflight: dict[int, Future] = {}
        self._lock = threading.Lock()

    def _fetch_block(self, b: int) -> bytes:
        start = b * BLOCK
        end = min(self.size, start + BLOCK) - 1
        if self.cache is not None:
            key = BlockCache.key(self.url, b)
            data = self.cache.get(key)
            if data is not None:
                return data
            data = http_range(self.url, start, end)
            self.cache.put(key, data)
            return data
        return http_range(self.url, start, end)

    def _block_future(self, b: int) -> Future:
        with self._lock:
            f = self._inflight.get(b)
            if f is None:
                f = self._pool.submit(self._fetch_block, b)
                self._inflight[b] = f
            return f

    def prefetch(self, offset: int, length: int) -> None:
        """Start fetching a range in the background (double buffering for the next tensor/layer)."""
        if length <= 0:
            return
        for b in range(offset // BLOCK, (offset + length - 1) // BLOCK + 1):
            self._block_future(b)

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        if self.cache is None and length <= BLOCK:
            # no cache: fetch exactly the bytes asked for, unless a prefetch already holds the block
            with self._lock:
                held = all(b in self._inflight for b in range(offset // BLOCK, (offset + length - 1) // BLOCK + 1))
            if not held:
                return http_range(self.url, offset, offset + length - 1)
        first, last = offset // BLOCK, (offset + length - 1) // BLOCK
        futs = [self._block_future(b) for b in range(first, last + 1)]
        parts = []
        for b, f in zip(range(first, last + 1), futs):
            data = f.result()
            lo = offset - b * BLOCK if b == first else 0
            hi = (offset + length) - b * BLOCK if b == last else len(data)
            parts.append(data[lo:hi])
        with self._lock:  # release finished blocks; the disk cache keeps them if enabled
            for b in range(first, last + 1):
                self._inflight.pop(b, None)
        return b"".join(parts)


ST_BYTES = {"F32": 4, "F16": 2, "BF16": 2, "U8": 1, "I8": 1, "F8_E4M3": 1, "U32": 4, "I32": 4, "I64": 8}


class RemoteSafetensors:
    def __init__(self, url: str, cache: BlockCache | None = None):
        self.url = url
        n = struct.unpack("<Q", http_range(url, 0, 7))[0]
        header = json.loads(http_range(url, 8, 8 + n - 1))
        self.metadata = header.pop("__metadata__", {}) or {}
        self.tensors = header
        self.data_start = 8 + n
        self.file = RemoteFile(url, cache=cache)

    def nbytes(self, name: str) -> int:
        a, b = self.tensors[name]["data_offsets"]
        return b - a

    def raw(self, name: str) -> bytes:
        a, b = self.tensors[name]["data_offsets"]
        return self.file.read(self.data_start + a, b - a)

    def prefetch(self, name: str) -> None:
        a, b = self.tensors[name]["data_offsets"]
        self.file.prefetch(self.data_start + a, b - a)
