from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from .git_state import GitStateError, GitStatePersister
from .state import StateStore


def source_version(row: dict) -> tuple:
    return tuple(row.get(key) for key in ("source_id", "updated_at", "selection_policy"))


@dataclass(frozen=True)
class SourceUpdate:
    row: dict
    expected_version: tuple
    queued_at: float


def merge_source_rows(payload: str, updates: dict[int, SourceUpdate]) -> tuple[str, set[int]]:
    sources = {}
    for line in payload.splitlines():
        if line.strip():
            row = json.loads(line)
            sources[int(row["cr_film_id"])] = row
    changed = False
    accepted = set()
    for film_id, update in updates.items():
        existing = sources.get(film_id, {})
        merged = {**existing, **update.row}
        if merged == existing:
            # A previous push may have succeeded before the connection broke.
            accepted.add(film_id)
            continue
        if existing.get("upload_status") == "success":
            continue
        if source_version(existing) != update.expected_version:
            # A different writer has already advanced this film. Its latest
            # selection or invalidation must not disappear on our retry.
            continue
        sources[film_id] = merged
        accepted.add(film_id)
        changed = True
    if not changed:
        return payload, accepted
    return "".join(json.dumps(sources[film_id], ensure_ascii=False) + "\n"
                   for film_id in sorted(sources)), accepted


def merge_scan_attempts(
    payload: str, updates: dict[int, list[dict]], handoffs: dict[int, str],
) -> tuple[str, dict[int, list[dict]]]:
    state = json.loads(payload)
    films = state["films"]
    changed = False
    latest = state.get("updated_at") or ""
    resolved = {}
    for film_id, arrivals in updates.items():
        row = films.setdefault(str(film_id), {"attempts": []})
        attempts = row.get("attempts", [])
        unique = {
            json.dumps(item, sort_keys=True): item
            for item in [*attempts, *arrivals]
        }
        combined = sorted(unique.values(), key=lambda item: item.get("attempted_at", ""))[-3:]
        if film_id in handoffs:
            resolved[film_id] = combined
        if combined != attempts:
            row["attempts"] = combined
            latest = max(latest, *(item.get("attempted_at") or "" for item in combined))
            changed = True
    if not changed:
        return payload, resolved
    state["updated_at"] = latest
    return json.dumps(state, ensure_ascii=False, indent=2) + "\n", resolved


class PreparationPublisher:
    """Publish verified sources and scan receipts without holding worker locks."""

    SCAN_INTERVAL_SECONDS = 30
    SCAN_BATCH_SIZE = 250

    def __init__(self, repo_root: Path, state_path: Path, manifest_path: Path):
        self.persister = GitStatePersister(repo_root)
        self.state_path = state_path
        self.manifest_path = manifest_path
        self._condition = threading.Condition()
        self._sources: dict[int, SourceUpdate] = {}
        self._publishing_sources = False
        self._attempts: dict[int, list[dict]] = defaultdict(list)
        self._handoffs: dict[int, str] = {}
        self._scan_resolutions: dict[int, tuple[str, list[dict]]] = {}
        self._scan_due: float | None = None
        self._scan_count = 0
        self._urgent = False
        self._closed = False
        self._failure: Exception | None = None
        self._threads = [
            threading.Thread(target=self._run, args=(worker,), name=worker.__name__)
            for worker in (self._publish_sources, self._publish_scan)
        ]

    def __enter__(self) -> PreparationPublisher:
        for thread in self._threads:
            thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        for thread in self._threads:
            thread.join()
        if exc is None:
            self.check()

    def check(self) -> None:
        with self._condition:
            if self._failure is not None:
                raise GitStateError("Could not publish source preparation checkpoints") from self._failure

    def record_source(self, row: dict, previous: dict) -> None:
        with self._condition:
            self.check()
            film_id = row["cr_film_id"]
            pending = self._sources.get(film_id)
            expected = pending.expected_version if pending else source_version(previous)
            self._sources[film_id] = SourceUpdate(dict(row), expected, time.monotonic())
            self._condition.notify_all()

    def record_attempt(self, film_id: int, attempt: dict) -> None:
        with self._condition:
            self.check()
            self._attempts[film_id].append(deepcopy(attempt))
            self._scan_count += 1
            if self._scan_due is None:
                self._scan_due = time.monotonic() + self.SCAN_INTERVAL_SECONDS
            if attempt.get("status") == "source_deep_scan_needed":
                self._handoffs[film_id] = attempt["attempted_at"]
                self._urgent = True
            self._condition.notify_all()

    def scan_status(self, film_id: int) -> tuple[bool, tuple[str, list[dict]] | None]:
        with self._condition:
            return film_id in self._handoffs, self._scan_resolutions.pop(film_id, None)

    def _run(self, publish) -> None:
        try:
            publish()
        except Exception as error:
            with self._condition:
                self._failure = error
                self._condition.notify_all()

    def _publish_sources(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._sources or self._closed or self._failure)
                if not self._sources:
                    return
                batch = self._sources
                self._sources = {}
                self._publishing_sources = True
            accepted = set()

            def merge(payload: str) -> str:
                nonlocal accepted
                updated, accepted = merge_source_rows(payload, batch)
                return updated

            try:
                self.persister.publish_preparation_delta(
                    self.manifest_path, "source", merge, lane="verified",
                )
            finally:
                with self._condition:
                    self._publishing_sources = False
                    self._condition.notify_all()
            for film_id, update in batch.items():
                outcome = "published" if film_id in accepted else "retained_remote"
                print(f"source_checkpoint_finished cr_film_id={film_id} outcome={outcome} "
                      f"publish_seconds={time.monotonic() - update.queued_at:.3f}", flush=True)

    def _publish_scan(self) -> None:
        while True:
            with self._condition:
                while not self._closed and self._failure is None:
                    remaining = None if self._scan_due is None else self._scan_due - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        break
                    # Keep new scan pushes out of the retry window of a ready
                    # source. The scan deadline still prevents starvation.
                    sources_pending = self._publishing_sources or self._sources
                    if not sources_pending and (self._urgent or self._scan_count >= self.SCAN_BATCH_SIZE):
                        break
                    self._condition.wait(timeout=remaining)
                if not self._attempts:
                    return
                batch = self._attempts
                handoffs = {film_id: self._handoffs[film_id] for film_id in batch
                            if film_id in self._handoffs}
                self._attempts = defaultdict(list)
                self._scan_due = None
                self._scan_count = 0
                self._urgent = False
            resolved = {}

            def merge(payload: str) -> str:
                nonlocal resolved
                updated, resolved = merge_scan_attempts(payload, batch, handoffs)
                return updated

            self.persister.publish_preparation_delta(
                self.state_path, "deep_scan" if handoffs else "attempt", merge, lane="scan",
            )
            outcomes = {}
            with self._condition:
                for film_id, attempts in resolved.items():
                    stamp = handoffs[film_id]
                    if self._handoffs.get(film_id) != stamp:
                        continue
                    del self._handoffs[film_id]
                    latest = attempts[-1]
                    if latest.get("attempted_at") == stamp and latest.get("status") == "source_deep_scan_needed":
                        outcomes[film_id] = "published"
                    else:
                        self._scan_resolutions[film_id] = (stamp, attempts)
                        outcomes[film_id] = "retained_remote"
            for film_id, outcome in outcomes.items():
                print(f"deep_handoff_finished cr_film_id={film_id} outcome={outcome}", flush=True)


class PreparationScanState(StateStore):
    """Keep the fast worker independent of filesystem and network checkpoints."""

    def __init__(self, path: Path, publisher: PreparationPublisher):
        super().__init__(path)
        self.publisher = publisher

    def _refresh_film(self, film_id: int) -> tuple[dict, bool]:
        row = super().film(film_id)
        pending, resolution = self.publisher.scan_status(film_id)
        if resolution is not None:
            stamp, attempts = resolution
            latest = (row.get("attempts") or [{}])[-1]
            # An old acknowledgement cannot replace attempts recorded
            # locally after that handoff was queued.
            if latest.get("attempted_at") == stamp and latest.get("status") == "source_deep_scan_needed":
                row["attempts"] = attempts
        return row, pending

    def film(self, film_id: int) -> dict:
        with self._lock:
            row, _ = self._refresh_film(film_id)
            return row

    def _save_attempt(self, film_id: int, event: str) -> None:
        self.publisher.record_attempt(film_id, self.film(film_id)["attempts"][-1])

    def deep_scan_ready(self, film_id: int, *, selection_policy: str, at: datetime | None = None) -> bool:
        with self._lock:
            _, pending = self._refresh_film(film_id)
            if pending:
                return False
            return super().deep_scan_ready(film_id, selection_policy=selection_policy, at=at)
