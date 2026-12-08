# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FileSystemTierManager: pure-Python filesystem tier for KV cache offloading.

Store path:
    Data is written to a temp file (<dest_path.tmp>) via os.write,
    then os.replace'd to the final path (without .tmp).

Load path:
    Data is read from the block file directly via os.readv into the
    provided memoryview slice.

File naming:  <base_path>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash_hex>.bin
              (hash-based subdirectories to limit directory fan-out)
"""

import json
import os
import threading
from collections import Counter, OrderedDict
from collections.abc import Iterable
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
    OffloadKey,
    ReqContext,
    make_offload_key,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.fs.io import (
    batch_load_block,
    batch_store_block,
    probe_o_direct,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

# How long a load worker waits on the manager lock between drain checks.
_MANAGER_LOCK_POLL_S: float = 0.5


class FileSystemTierManager(SecondaryTierManager):
    """Pure-Python disk-backed secondary tier.

    Read-priority threads service load jobs preferentially; write-priority
    threads service store jobs preferentially.  Both groups can drain either
    queue, so neither starves.

    submit_store / submit_load are non-blocking: they enqueue tasks and return.
    get_finished_jobs() polls job completion and returns completed JobResults.

    Cross-process sharing:
        KV cache sharing between multiple vLLM instances using the same
        `root_dir` (e.g., via a shared PVC) works by default: `NONE_HASH`
        (the chain-hash seed for block content hashes) is derived from a fixed
        default seed, so identical token content produces identical block
        filenames across instances. Setting the `PYTHONHASHSEED` environment
        variable to the same value on all instances overrides the default seed,
        and is required to share a cache when using a non-cryptographic
        prefix-caching hash algorithm, which seeds `NONE_HASH` randomly.
    """

    allows_deferred_primary: ClassVar[bool] = True
    medium: ClassVar[Medium] = Medium.STORAGE
    CACHE_BYTES = "vllm:kv_offload_fs_cache_bytes"
    CACHE_ENTRIES = "vllm:kv_offload_fs_cache_entries"

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        if extra_config.get("max_bytes") is None:
            return {}
        return {
            cls.CACHE_BYTES: OffloadingGaugeMetadata(
                documentation="Current filesystem KV cache block-data bytes."
            ),
            cls.CACHE_ENTRIES: OffloadingGaugeMetadata(
                documentation="Current filesystem KV cache block entry count."
            ),
        }

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: "ParentContext",
        tier_type: str,
        root_dir: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        max_bytes: int | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
    ):
        """Args:
        offloading_spec: Contains normalized offloading configuration and
            blocks_per_chunk.
        parent_ctx: Handles into the composing tiering manager.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        root_dir: Root directory for block files.
        n_read_threads: Number of read-priority I/O threads.
        n_write_threads: Number of write-priority I/O threads.
        enable_kv_events: Emit BlockStored KV events for blocks
            successfully stored to this tier. Effective only when KV
            cache events are enabled globally (kv_events_config).
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        max_bytes: Maximum block-data bytes stored in this rank's mapped
            filesystem directory. `None` preserves unbounded behavior.
        backpressure_detector: Optional backpressure detector.
        access_mode: `read` serves loads but never writes blocks, `write`
            writes blocks but never serves loads, and `readwrite` (default)
            does both.

        """
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        if isinstance(max_bytes, bool) or (
            max_bytes is not None and not isinstance(max_bytes, int)
        ):
            raise TypeError("max_bytes must be a non-negative integer or None")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes must be a non-negative integer or None")
        if max_bytes is not None and not self.access_mode.can_write:
            raise ValueError("max_bytes cannot be set when access_mode is read-only")
        self.max_bytes = max_bytes
        self.locality = Locality(locality) if locality is not None else None

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )
        # Track in-flight store jobs for lookup invalidation and KV events.
        self._store_jobs: dict[JobId, TransferJob] = {}
        # Keys of in-flight load (promotion) jobs, so a failed load can mark
        # its own cached lookup verdicts False (see get_finished_jobs).
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}
        # Fatal errors recorded by FS worker threads.
        self._job_errors: dict[JobId, Exception] = {}
        # Per load job: how many blocks loaded before a failure (partial keep).
        # Written by the pool worker inside the load task before it raises (so
        # before task_done publishes the job); read on the scheduler thread in
        # get_finished_jobs only for job ids the finished queue returned. Under
        # the GIL that read cannot observe the finished job without the prior
        # write, so no extra lock is needed (get_finished is itself lock-free).
        self._load_progress: dict[JobId, int] = {}
        # Block count per in-flight job, used to report transfer_bytes. Loads
        # count their keys; stores count the blocks actually written (set by
        # the pool worker, same ordering as _load_progress).
        self._job_block_counts: dict[JobId, int] = {}
        self._skipped_store_jobs: set[JobId] = set()
        self._evicted_store_keys: dict[JobId, list[OffloadKey]] = {}

        self._block_size: int = self.block_size_bytes

        # Opt in; FileMapper enables it only for a parallelism-invariant block.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )
        self._storage_dir = f"{self.file_mapper.base_path}_r{self.file_mapper.rank}"
        self._capacity_lock = threading.Lock()
        self._entries: OrderedDict[str, int] = OrderedDict()
        self._cache_bytes = 0
        self._reserved_bytes = 0
        self._protected_paths: Counter[str] = Counter()
        self._writing_paths: set[str] = set()

        config_path = self.file_mapper.get_config_file_path()

        # Write config file. A read-only tier must not write anything, and may
        # be backed by a read-only mount (where even mkdir fails), so only a
        # writable tier touches the directory or creates the file.
        if self.access_mode.can_write:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            if not os.path.exists(config_path):
                with open(config_path, "w") as f:
                    json.dump(
                        self.file_mapper.get_run_config(), f, indent=2, sort_keys=True
                    )

        if max_bytes is not None:
            self._scan_cache()
            with self._capacity_lock:
                self._evict_locked(max(self._cache_bytes - max_bytes, 0), set())
            if self._cache_bytes > max_bytes:
                raise OSError("Cannot reduce existing filesystem cache to max_bytes")

        # Prefer O_DIRECT to bypass the page cache, but fall back to buffered
        # I/O on filesystems that reject it (e.g. overlayfs, some NFS mounts)
        # rather than failing every block.
        # This can result in a write as part of the probe even if we are in
        # read only mode.
        self._use_o_direct = probe_o_direct(os.path.dirname(config_path))
        if not self._use_o_direct:
            logger.warning(
                "O_DIRECT is not supported at '%s'; falling back to buffered "
                "I/O for the '%s' KV offload tier.",
                root_dir,
                tier_type,
            )

        self._pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_py_fs",
        )

        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)
        # Set while drain_jobs() / shutdown waits on the pool
        self._draining = False

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    def _scan_cache(self) -> None:
        """Build the LRU index once at startup from file modification times."""
        entries = []
        if os.path.isdir(self._storage_dir):
            for dirpath, _, filenames in os.walk(self._storage_dir):
                for filename in filenames:
                    if not filename.endswith(".bin"):
                        continue
                    path = os.path.join(dirpath, filename)
                    try:
                        stat = os.stat(path)
                    except FileNotFoundError:
                        continue
                    entries.append((stat.st_mtime_ns, path, stat.st_size))
        entries.sort()
        self._entries.update((path, size) for _, path, size in entries)
        self._cache_bytes = sum(self._entries.values())

    @staticmethod
    def _path_key(path: str) -> OffloadKey | None:
        try:
            group_dir = os.path.basename(os.path.dirname(path))
            group_idx = int(group_dir.rsplit("_g", 1)[1])
            block_hash = bytes.fromhex(os.path.basename(path)[:-4])
            return make_offload_key(block_hash, group_idx)
        except (IndexError, ValueError):
            return None

    def _evict_locked(
        self, bytes_to_free: int, protected: set[str]
    ) -> tuple[list[OffloadKey], int]:
        if bytes_to_free <= 0:
            return [], 0
        evicted: list[OffloadKey] = []
        freed = 0
        candidates = []
        available = 0
        for path, size in self._entries.items():
            if path in protected or path in self._protected_paths:
                continue
            candidates.append((path, size))
            available += size
            if available >= bytes_to_free:
                break
        if available < bytes_to_free:
            return [], 0
        for path, size in candidates:
            if freed >= bytes_to_free:
                break
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError:
                continue
            self._entries.pop(path, None)
            self._cache_bytes -= size
            freed += size
            key = self._path_key(path)
            if key is not None:
                evicted.append(key)
        return evicted, freed

    def _unprotect(self, paths: Iterable[str]) -> None:
        for path in paths:
            self._protected_paths[path] -= 1
            if self._protected_paths[path] == 0:
                del self._protected_paths[path]

    def _store_batch(self, job_id: JobId, paths: list[str], offsets: list[int]) -> int:
        if self.max_bytes is None:
            return batch_store_block(
                paths,
                self._primary_kv_view,
                offsets,
                self._block_size,
                self._use_o_direct,
            )
        unique = dict(zip(paths, offsets))
        with self._capacity_lock:
            if self._writing_paths.intersection(unique):
                self._skipped_store_jobs.add(job_id)
                return 0
            missing = []
            for path, offset in unique.items():
                if path in self._entries and not os.path.exists(path):
                    self._cache_bytes -= self._entries.pop(path)
                if path in self._entries:
                    self._entries.move_to_end(path)
                elif os.path.exists(path):
                    try:
                        size = os.path.getsize(path)
                    except OSError:
                        missing.append((path, offset))
                    else:
                        self._entries[path] = size
                        self._cache_bytes += size
                else:
                    missing.append((path, offset))

            needed = len(missing) * self._block_size
            if needed > self.max_bytes:
                self._skipped_store_jobs.add(job_id)
                logger.warning(
                    "Skipping filesystem KV cache store for job %s: "
                    "the batch does not fit in max_bytes=%s.",
                    job_id,
                    self.max_bytes,
                )
                return 0
            required = max(
                self._cache_bytes + self._reserved_bytes + needed - self.max_bytes,
                0,
            )
            evicted, freed = self._evict_locked(required, set(unique))
            if evicted:
                self._evicted_store_keys[job_id] = evicted
            required -= freed
            if required > 0:
                self._skipped_store_jobs.add(job_id)
                logger.warning(
                    "Skipping filesystem KV cache store for job %s: "
                    "the batch does not fit in max_bytes=%s.",
                    job_id,
                    self.max_bytes,
                )
                return 0
            if not missing:
                return 0
            store_paths = [path for path, _ in missing]
            self._reserved_bytes += needed
            self._protected_paths.update(store_paths)
            self._writing_paths.update(store_paths)

        try:
            return batch_store_block(
                store_paths,
                self._primary_kv_view,
                [offset for _, offset in missing],
                self._block_size,
                self._use_o_direct,
            )
        finally:
            with self._capacity_lock:
                self._reserved_bytes -= needed
                self._unprotect(store_paths)
                self._writing_paths.difference_update(store_paths)
                for path in store_paths:
                    try:
                        size = os.path.getsize(path)
                    except FileNotFoundError:
                        size = 0
                    except OSError:
                        size = self._block_size
                    self._cache_bytes += size - self._entries.pop(path, 0)
                    if size:
                        self._entries[path] = size

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._store_jobs[job_id] = job_metadata
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]

        def store_task() -> None:
            self._job_block_counts[job_id] = self._store_batch(job_id, paths, offsets)

        self._pool.enqueue_store(job_id, 1, [store_task])

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id

        def load_task() -> None:
            try:
                materialized = self._materialize_under_lock(job_metadata)
            except Exception as exc:
                # Allocation raised an error that must be propagated
                # to the scheduler thread.
                self._job_errors[job_id] = exc
                raise
            if not materialized:
                # Job materialization failed / could not acquire lock;
                # Setup state for safe job reaping.
                self._job_block_counts[job_id] = 0
                self._load_job_keys[job_id] = []
                return

            keys = list(job_metadata.keys)
            self._job_block_counts[job_id] = len(keys)
            self._load_job_keys[job_id] = list(keys)
            # TODO (varun): Path generation is expensive. Consider doing in
            # Scheduler thread.
            paths = [self.file_mapper.get_file_name(k) for k in keys]
            offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]
            assert len(paths) == len(offsets)

            protected = False
            if self.max_bytes is not None and paths:
                with self._capacity_lock:
                    self._protected_paths.update(paths)
                protected = True
            loaded_count = 0
            failed_path: str | None = None
            try:
                batch_load_block(
                    paths,
                    self._primary_kv_view,
                    offsets,
                    self._block_size,
                    self._use_o_direct,
                )
                loaded_count = len(paths)
            except OSError as exc:
                # Runs on the pool worker thread. Record how many blocks loaded
                # before the failure so get_finished_jobs can keep them; this
                # write precedes task_done, so the scheduler reads it safely
                # under the GIL once the finished queue hands back this job.
                num_succeeded = getattr(exc, "num_succeeded", 0)
                loaded_count = num_succeeded
                if 0 <= num_succeeded < len(paths):
                    failed_path = paths[num_succeeded]
                self._load_progress[job_id] = num_succeeded
                # Surfaces errno (e.g. EMFILE "Too many open files") for both
                # the C and Python load paths.
                logger.debug(
                    "Load of %d blocks for job %s failed at block %d: %s",
                    len(paths),
                    job_id,
                    num_succeeded,
                    exc,
                )
                raise
            finally:
                if protected:
                    with self._capacity_lock:
                        self._unprotect(paths)
                        for path in paths[:loaded_count]:
                            if path in self._entries:
                                self._entries.move_to_end(path)
                        if failed_path is not None and failed_path in self._entries:
                            try:
                                size = os.path.getsize(failed_path)
                            except FileNotFoundError:
                                self._cache_bytes -= self._entries.pop(failed_path)
                            except OSError:
                                pass
                            else:
                                prev = self._entries[failed_path]
                                if size != prev:
                                    self._entries[failed_path] = size
                                    self._cache_bytes += size - prev

        self._pool.enqueue_load(job_id, 1, [load_task])

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Collect finished jobs; a failed promotion marks only its failed keys
        as a miss here (scheduler thread)."""
        if self._job_errors:
            # Raise allocation errors in scheduler thread.
            raise next(iter(self._job_errors.values()))
        results = []
        for job_id, success, transfer_time in self._pool.get_finished():
            skipped = False
            evicted: list[OffloadKey] = []
            if self.max_bytes is not None:
                with self._capacity_lock:
                    skipped = job_id in self._skipped_store_jobs
                    self._skipped_store_jobs.discard(job_id)
                    evicted = self._evicted_store_keys.pop(job_id, [])
            success = success and not skipped
            if evicted:
                self._lookup_manager.mark_miss(evicted)
                if self.events is not None:
                    self.events.append(
                        OffloadingEvent(
                            keys=evicted,
                            medium=self.medium,
                            removed=True,
                            locality=self.locality,
                        )
                    )
            block_count = self._job_block_counts.pop(job_id, None)
            transfer_bytes = (
                block_count * self._block_size if block_count is not None else None
            )
            job = self._store_jobs.pop(job_id, None)
            if job is not None and success:
                # Successful store makes previously absent keys known-present.
                self._lookup_manager.mark_present(job.keys)
                if self.events is not None and job.keys:
                    self.events.append(
                        OffloadingEvent(
                            keys=list(job.keys),
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                            req_context=job.req_context,
                        )
                    )
            load_keys = self._load_job_keys.pop(job_id, None)
            num_succeeded = self._load_progress.pop(job_id, 0)
            if load_keys is not None and not success:
                # A batched load stops at the first bad block and reports how
                # many loaded before it. Those earlier blocks are kept in the
                # primary tier (reported via successful_keys); only this block
                # and the ones after it are marked a miss and recomputed.
                successful = load_keys[:num_succeeded]
                failed = load_keys[num_succeeded:]
                self._lookup_manager.mark_miss(failed)
                results.append(
                    JobResult(
                        job_id=job_id,
                        success=False,
                        successful_keys=tuple(successful) if successful else None,
                        transfer_time=transfer_time,
                        transfer_bytes=transfer_bytes,
                    )
                )
                continue
            results.append(
                JobResult(
                    job_id=job_id,
                    success=success,
                    transfer_time=transfer_time,
                    transfer_bytes=transfer_bytes,
                )
            )
        return results

    @override
    def get_stats(self) -> OffloadingConnectorStats | None:
        if self.max_bytes is None:
            return None
        stats = OffloadingConnectorStats()
        stats.set_gauge(self.CACHE_BYTES, self._cache_bytes)
        stats.set_gauge(self.CACHE_ENTRIES, len(self._entries))
        return stats

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @contextmanager
    def _drain_scope(self):
        """Mark the tier as draining when the block runs"""
        self._draining = True
        try:
            yield
        finally:
            self._draining = False

    def _materialize_under_lock(self, transfer_job: TransferJob) -> bool:
        """Determine if the manager_lock can be acquired and materialize
        job under the lock.
        Returns True, if lock acquired and materialization successful.
        Returns False, if lock can't be acquired or materialization failed.
        Raise if materialize() raises.
        """
        while True:
            if self._draining:
                return False
            if self.manager_lock.acquire(timeout=_MANAGER_LOCK_POLL_S):
                try:
                    return transfer_job.materialize()
                finally:
                    self.manager_lock.release()

    @override
    def drain_jobs(self) -> None:
        """Block until all in-flight transfers in the threadpool finish."""
        with self._drain_scope():
            self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        """Release resources held by this tier.

        Shuts down the lookup manager and the thread pool,
        clearing pending tasks and waiting for active threads to complete.
        """
        self._lookup_manager.shutdown()
        with self._drain_scope():
            self._pool.shutdown(wait=True)
