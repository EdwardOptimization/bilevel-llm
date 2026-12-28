"""
Spawn-Safe Multi-Process Deterministic Batch Prefetcher (`tools/streamlm_harness/prefetch.py`).

Eliminates main-thread Python `generate_batch(...)` stalls between GPU kernel launches:
  * Uses `multiprocessing.get_context("spawn")` with `CUDA_VISIBLE_DEVICES=""` in workers,
    guaranteeing zero CUDA fork hazards even when instantiated after GPU initialization.
  * Preserves 100% bit-for-bit identical batch dictionaries vs. synchronous generation
    because every `(key, kwargs)` task carries its explicit deterministic RNG `seed`.
  * Maintains a bounded sliding window (`max_inflight`) so memory footprint stays O(1).
"""

from __future__ import annotations

import importlib.util
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

_WORKER_GEN: Any = None


def _worker_init(
    module_path: str,
    class_name: str,
    init_kwargs: Dict[str, Any],
    repo_root: str,
) -> None:
    """Initialize one persistent CPU ecology generator inside a CUDA-isolated worker."""
    global _WORKER_GEN
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if repo_root and repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    mod_p = Path(module_path).resolve()
    parent_dir = str(mod_p.parent.parent)
    if parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)

    spec = importlib.util.spec_from_file_location(f"_prefetch_gen_{mod_p.stem}", str(mod_p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load generator module from {mod_p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, class_name)
    _WORKER_GEN = cls(**(init_kwargs or {}))


def _worker_call(method_name: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    global _WORKER_GEN
    if _WORKER_GEN is None:
        raise RuntimeError("Prefetch worker generator not initialized")
    fn = getattr(_WORKER_GEN, method_name)
    return fn(**kwargs)


class AsyncBatchPrefetcher:
    """Persistent multi-process CPU batch prefetcher with bounded in-flight queue and wait-time telemetry."""

    def __init__(
        self,
        module_path: str | Path,
        class_name: str,
        init_kwargs: Optional[Dict[str, Any]] = None,
        num_workers: Optional[int] = None,
        max_inflight: int = 16,
        repo_root: Optional[str | Path] = None,
    ) -> None:
        mod_p = Path(module_path).resolve()
        if not mod_p.is_file():
            raise FileNotFoundError(f"Generator module not found: {mod_p}")
        cpu_cnt = os.cpu_count() or 8
        self.num_workers = int(num_workers) if num_workers is not None else max(2, min(10, cpu_cnt // 3))
        self.max_inflight = max(self.num_workers, int(max_inflight))
        root_str = str(Path(repo_root).resolve()) if repo_root else str(mod_p.parents[2])

        ctx = mp.get_context("spawn")
        self._pool: Optional[ProcessPoolExecutor] = ProcessPoolExecutor(
            max_workers=self.num_workers,
            mp_context=ctx,
            initializer=_worker_init,
            initargs=(str(mod_p), str(class_name), dict(init_kwargs or {}), root_str),
        )
        self.total_batches_yielded = 0
        self.total_wait_sec = 0.0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def __enter__(self) -> "AsyncBatchPrefetcher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def iter_batches(
        self,
        specs: Sequence[Tuple[Any, Dict[str, Any]]],
        method_name: str = "generate_batch",
    ) -> Iterator[Tuple[Any, Dict[str, Any]]]:
        """Yield `(key, batch_dict)` in exact `specs` order while keeping `max_inflight` tasks queued ahead."""
        if self._pool is None:
            raise RuntimeError("AsyncBatchPrefetcher is already closed")
        n = len(specs)
        inflight: List[Tuple[Any, Future[Dict[str, Any]]]] = []
        submit_idx = 0

        while submit_idx < min(n, self.max_inflight):
            key, kw = specs[submit_idx]
            inflight.append((key, self._pool.submit(_worker_call, method_name, kw)))
            submit_idx += 1

        read_idx = 0
        while read_idx < n:
            key, fut = inflight[read_idx]
            t0 = time.perf_counter()
            batch = fut.result()
            self.total_wait_sec += time.perf_counter() - t0
            self.total_batches_yielded += 1
            # Release reference immediately so memory is freed after consumer finishes generation
            inflight[read_idx] = (None, None)  # type: ignore[assignment]
            read_idx += 1

            if submit_idx < n:
                n_key, n_kw = specs[submit_idx]
                inflight.append((n_key, self._pool.submit(_worker_call, method_name, n_kw)))
                submit_idx += 1

            yield key, batch

    def iter_generation_triplets(
        self,
        gen_specs: Sequence[Tuple[int, Dict[str, Any], Dict[str, Any], Dict[str, Any]]],
        method_name: str = "generate_batch",
    ) -> Iterator[Tuple[int, Dict[str, Any], Dict[str, Any], Dict[str, Any]]]:
        """Convenience helper yielding `(g, tr_batch, conf256_batch, conf1k_batch)` per generation."""
        flat_specs: List[Tuple[Tuple[int, int], Dict[str, Any]]] = []
        for g, kw_tr, kw_256, kw_1k in gen_specs:
            flat_specs.append(((g, 0), kw_tr))
            flat_specs.append(((g, 1), kw_256))
            flat_specs.append(((g, 2), kw_1k))

        it = self.iter_batches(flat_specs, method_name=method_name)
        for _ in range(len(gen_specs)):
            (g0, _), b_tr = next(it)
            (g1, _), b_256 = next(it)
            (g2, _), b_1k = next(it)
            if not (g0 == g1 == g2):
                raise RuntimeError(f"Prefetch triplet order mismatch: {g0}, {g1}, {g2}")
            yield g0, b_tr, b_256, b_1k
