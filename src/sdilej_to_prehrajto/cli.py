from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

from .backlog import load_backlog
from .git_state import GitStatePersister
from .language import WhisperLanguageDetector
from .matching import RELEASE_RUNTIMES
from .models import Film
from .preparation_state import PreparationPublisher, PreparationScanState
from .pipeline import MAX_PILOT_FILMS, SyncPipeline, plan_sha, write_plan, write_report
from .prehrajto import login as login_prehrajto
from .ranking import SOURCE_SCAN_POLICY, discovery_policy
from .sdilej import SdilejProvider
from .source_accounts import SourceCooldown, source_session_factory
from .state import StateStore
from .sources import SelectedSourceStore
from .subtitles import SubtitleQueue


def repo_root() -> Path:
    workspace = os.environ.get("GITHUB_WORKSPACE")
    if workspace:
        return Path(workspace).resolve()
    current = Path.cwd().resolve()
    if (current / "backlog/films.jsonl.gz").exists():
        return current
    return Path(__file__).resolve().parents[2]


REPO_ROOT = repo_root()
MAX_CONTINUOUS_FILMS = 50
MAX_UPLOAD_WORKERS = 1
MAX_PREPARE_FILMS = 200
MAX_PREPARE_WORKERS = 6
MAX_DEEP_PREPARE_WORKERS = 3
FAST_DISCOVERY_CANDIDATES = 3
FAST_DISCOVERY_TIMEOUT_SECONDS = 90
DEEP_DISCOVERY_TIMEOUT_SECONDS = 900
DEEP_REVIEWS_PER_PASS = 4


def exclude_uploaded_films(
    films: list[Film], upload_state: StateStore
) -> list[Film]:
    return [film for film in films if not upload_state.uploaded(film.cr_film_id)]


def edition_reviews(
    films: list[Film], scan_state: StateStore, upload_state: StateStore,
    sources: SelectedSourceStore,
) -> set[int]:
    """Revisit known sources promptly when their documented runtime changes."""
    reviews = set()
    for film in films:
        if (film.cr_film_id, film.year) not in RELEASE_RUNTIMES:
            continue
        film_id = film.cr_film_id
        if sources.candidate(film_id, for_reverification=True) is None:
            continue
        transfer = upload_state.snapshot(film_id)
        if any(transfer.get(key) for key in ("upload", "prepared", "previous_target_id", "claim")):
            continue
        if any(attempt.get("target_video_id") for attempt in transfer.get("attempts", [])):
            continue
        attempts = scan_state.snapshot(film_id).get("attempts", [])
        if not attempts or attempts[-1].get("selection_policy") != discovery_policy(film):
            reviews.add(film_id)
    return reviews


def recover_failed_sources(upload_state: StateStore, sources: SelectedSourceStore) -> int:
    """Let the producer rediscover repeatedly unavailable, untransferred files.

    Only the producer owns the source manifest. Never discard target IDs,
    change a source for an existing target, or invalidate on a single outage.
    """
    recovered = 0
    for film_id in list(upload_state.data['films']):
        row = upload_state.snapshot(int(film_id))
        if any(row.get(key) for key in ('upload', 'prepared', 'previous_target_id', 'claim')):
            continue
        attempts = row.get('attempts') or []
        source = sources.candidate(int(film_id))
        if source is None or sources.uploaded(int(film_id)) or len(attempts) < 3:
            continue
        if any(attempt.get('target_video_id') for attempt in attempts):
            continue
        if not all(attempt.get('status') == 'source_refresh_failed'
                   and str(attempt.get('source_id')) == source.source_id
                   and str(attempt.get('reason', '')).startswith('Source detail has no authenticated download link;')
                   for attempt in attempts[-3:]):
            continue
        sources.record({'cr_film_id': int(film_id), 'selection_policy': 'unavailable-source',
                        'source_status': 'rediscovery_needed'})
        print(f'source_rediscovery_needed film_id={film_id} source_id={source.source_id}', flush=True)
        recovered += 1
    return recovered


def additional_worker_count(
    workers: int, plan_size: int, *, refill_enabled: bool = False
) -> int:
    if plan_size == 0:
        return 0
    capacity = workers if refill_enabled else min(workers, plan_size)
    return max(0, capacity - 1)


def deep_prepare_worker_count(workers: int) -> int:
    """Reserve fast capacity while scaling the accumulated deep queue."""
    return min(MAX_DEEP_PREPARE_WORKERS, max(0, workers - 1))


def prepare_source_batch(
    pipelines: list[SyncPipeline],
    films: list[Film],
    limit: int,
    *,
    max_scan: int,
    deadline_monotonic: float | None,
    deep_scan_only: bool = False,
    priority_film_ids: set[int] | None = None,
) -> list[dict]:
    """Search disjoint backlog slices concurrently and merge their results."""
    # A catalog-ordered retry loop can revisit thousands of high-ranked films
    # before reaching an unavailable cached source. Prioritize recovery, then
    # serve the least recently visited films (stable ties retain catalog rank).
    state = pipelines[0].state
    sources = pipelines[0].selected_sources

    priority_ids = priority_film_ids or set()

    def scan_priority(film: Film) -> tuple[bool, bool, bool, str]:
        source = sources.get(film.cr_film_id) or {}
        attempts = state.snapshot(film.cr_film_id).get("attempts") or []
        policy = discovery_policy(film)
        changed_policy = policy != SOURCE_SCAN_POLICY and (
            not attempts or attempts[-1].get("selection_policy") != policy
        )
        return (
            film.cr_film_id not in priority_ids,
            source.get("source_status") != "rediscovery_needed"
            and sources.candidate(film.cr_film_id, for_reverification=True) is None,
            not changed_policy,
            (attempts[-1].get("attempted_at") or "") if attempts else "",
        )

    films = sorted(films, key=scan_priority)
    worker_count = min(len(pipelines), limit)
    base_limit, extra = divmod(limit, worker_count)

    def prepare(worker_index: int) -> list[dict]:
        worker_limit = base_limit + (1 if worker_index < extra else 0)
        lane_options = {"deep_scan_only": True} if deep_scan_only else {}
        worker_films = films[worker_index::worker_count]
        if deep_scan_only:
            if priority_ids:
                lane_options["review_film_ids"] = priority_ids
            # Review newly escalated candidates promptly while still giving old
            # failures a turn. Interleave within each worker's disjoint slice.
            urgent, incoming, retries, other = [], [], [], []
            for film in worker_films:
                source = sources.get(film.cr_film_id) or {}
                if film.cr_film_id in priority_ids or source.get("source_status") == "rediscovery_needed":
                    urgent.append(film)
                    continue
                attempts = state.snapshot(film.cr_film_id).get("attempts") or []
                if not state.deep_scan_ready(film.cr_film_id, selection_policy=discovery_policy(film)):
                    other.append(film)
                elif attempts[-1].get("status") == "source_deep_scan_needed":
                    incoming.append(film)
                else:
                    retries.append((attempts[-1].get("attempted_at") or "", film))
            # Prioritizing cached sources helps the initial search, but a
            # failed cached source must take its turn behind older retries.
            # Keep the existing order for equal timestamps.
            retries.sort(key=lambda retry: retry[0])
            worker_films = urgent + [
                film for pair in zip_longest(incoming, (film for _, film in retries))
                for film in pair if film is not None
            ] + other
        return pipelines[worker_index].prepare_sources(
            worker_films,
            worker_limit,
            max_scan=max_scan,
            deadline_monotonic=deadline_monotonic,
            **lane_options,
        )

    if worker_count == 1:
        return prepare(0)
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        batches = executor.map(prepare, range(worker_count))
        return [row for batch in batches for row in batch]


def required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} is required")
    return value


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument(
        "mode", choices=("plan", "prepare", "upload", "continuous", "export-results")
    )
    result.add_argument("--limit", type=int, default=1)
    result.add_argument("--approved-plan-sha")
    result.add_argument("--approved-plan-file", type=Path)
    result.add_argument("--backlog", type=Path, default=REPO_ROOT / "backlog/films.jsonl.gz")
    result.add_argument("--state", type=Path, default=REPO_ROOT / "state/sync.json")
    result.add_argument("--plan-out", type=Path, default=REPO_ROOT / "artifacts/plan.json")
    result.add_argument("--report-out", type=Path, default=REPO_ROOT / "artifacts/plan.md")
    result.add_argument(
        "--results-out",
        type=Path,
        default=REPO_ROOT / "manifests/film-results.jsonl",
    )
    result.add_argument("--persist-git-state", action="store_true")
    result.add_argument("--max-scan", type=int, default=200)
    result.add_argument("--priority-film-id", type=int, action="append", default=[])
    result.add_argument("--prepare-runtime-minutes", type=int, default=0)
    result.add_argument(
        "--prepare-workers",
        type=int,
        default=int(os.environ.get("PREPARE_WORKERS", "1")),
    )
    result.add_argument(
        "--workers", type=int,
        default=int(os.environ.get("UPLOAD_WORKERS", str(MAX_UPLOAD_WORKERS))),
    )
    return result


def prepare_source_lane(
    pipelines: list[SyncPipeline],
    films: list[Film],
    limit: int,
    *,
    max_scan: int,
    deadline_monotonic: float | None,
    deep_scan_only: bool = False,
    priority_film_ids: set[int] | None = None,
    publisher: PreparationPublisher | None = None,
) -> list[dict]:
    """Keep one preparation lane active until its workflow deadline."""
    plan: list[dict] = []
    pipeline = pipelines[0]
    pending_reviews = set(priority_film_ids or set())
    if pending_reviews:
        pending_reviews.intersection_update(film.cr_film_id for film in films)
    try:
        while True:
            if publisher is not None:
                publisher.check()
            pass_scan = max_scan
            if deep_scan_only and deadline_monotonic is not None:
                # Re-read current priorities between short passes so fresh
                # fast-lane findings can enter the running deep scan.
                pass_scan = min(max_scan, max(DEEP_REVIEWS_PER_PASS, len(pending_reviews)))
            prior_attempts = {
                film_id: pipeline.state.snapshot(film_id).get("attempts")
                for film_id in pending_reviews
            }
            batch = prepare_source_batch(
                pipelines,
                films,
                limit,
                max_scan=pass_scan,
                deadline_monotonic=deadline_monotonic,
                deep_scan_only=deep_scan_only,
                priority_film_ids=pending_reviews,
            )
            # Consume each explicit override only after an attempt or an
            # existing result. A shared source cooldown may end the pass
            # before the requested film was inspected.
            pending_reviews = {
                film_id for film_id in pending_reviews
                if pipeline.state.snapshot(film_id).get("attempts") == prior_attempts[film_id]
                and not pipeline.state.uploaded(film_id)
                and not pipeline.selected_sources.uploaded(film_id)
                and pipeline.selected_sources.candidate(film_id) is None
            }
            plan.extend(batch)
            if deadline_monotonic is None or time.monotonic() >= deadline_monotonic:
                break
            if not batch:
                remaining = max(0.0, deadline_monotonic - time.monotonic())
                time.sleep(min(5.0, remaining))
    finally:
        # Source, deep-queue and negative-result events already have bounded
        # durable checkpoint intervals. Flushing every empty polling pass
        # defeats those intervals and floods main with operational commits.
        if publisher is None:
            pipeline.selected_sources.compact()
            pipeline.state.persist_external("flush")
    return plan


def main() -> int:
    try:
        return _main()
    except SourceCooldown as cooldown:
        # Wait here instead of letting the service restart into another login.
        print(f"sdilej_cooldown_wait seconds={cooldown.seconds:.0f}", flush=True)
        time.sleep(cooldown.seconds)
        return 0


def _main() -> int:
    args = parser().parse_args()
    default_scan = REPO_ROOT / "state/source-scan.json"
    if args.mode == "prepare" and args.persist_git_state and args.state.resolve() in {
        REPO_ROOT / "state/sync.json", default_scan,
    }:
        with PreparationPublisher(
            REPO_ROOT, default_scan, REPO_ROOT / "manifests/selected-sources.jsonl",
        ) as publisher:
            return run(args, publisher)
    return run(args)


def run(args: argparse.Namespace, publisher: PreparationPublisher | None = None) -> int:
    source_manifest_path = REPO_ROOT / "manifests/selected-sources.jsonl"
    if args.mode == "export-results":
        SelectedSourceStore(source_manifest_path).export_results(
            args.state, args.results_out
        )
        print(f"results={args.results_out}")
        return 0
    if args.mode == "prepare":
        maximum = MAX_PREPARE_FILMS
    elif args.mode == "continuous":
        maximum = MAX_CONTINUOUS_FILMS
    else:
        maximum = MAX_PILOT_FILMS
    if not 1 <= args.limit <= maximum:
        raise ValueError(f"Limit must be between 1 and {maximum}")
    if args.mode == "continuous" and os.environ.get("CONTINUOUS_ENABLED") != "true":
        raise RuntimeError("Continuous mode requires CONTINUOUS_ENABLED=true")
    if not 1 <= args.workers <= MAX_UPLOAD_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_UPLOAD_WORKERS}")
    if not 0 <= args.prepare_runtime_minutes <= 330:
        raise ValueError("--prepare-runtime-minutes must be between 0 and 330")
    if not 1 <= args.prepare_workers <= MAX_PREPARE_WORKERS:
        raise ValueError(
            f"--prepare-workers must be between 1 and {MAX_PREPARE_WORKERS}"
        )
    default_state = REPO_ROOT / "state/sync.json"
    if args.mode in {"plan", "prepare"} and args.state.resolve() == default_state:
        args.state = REPO_ROOT / "state/source-scan.json"
    open_source_session = source_session_factory()
    source_session = open_source_session()
    target_session = None
    if args.mode != "prepare":
        target_email = required_env("PREHRAJTO_EMAIL")
        target_password = required_env("PREHRAJTO_PASSWORD")
        target_session = login_prehrajto(target_email, target_password)
    subtitle_path = REPO_ROOT / "plans/subtitle-followup.jsonl"
    persisted_extras = [subtitle_path]
    if args.mode in {"plan", "prepare"}:
        persisted_extras.append(source_manifest_path)
    persister = (
        GitStatePersister(
            REPO_ROOT,
            tuple(persisted_extras),
        )
        if args.persist_git_state and publisher is None
        else None
    )
    state = (
        PreparationScanState(args.state, publisher) if publisher is not None
        else StateStore(args.state, on_persist=persister)
    )
    if args.mode in {"upload", "continuous"}:
        released_claims = state.release_claims_from_other_run(
            os.environ.get("GITHUB_RUN_ID")
        )
        if released_claims:
            print(f"released_orphaned_claims={released_claims}", flush=True)
    subtitle_queue = SubtitleQueue(subtitle_path)
    selected_sources = SelectedSourceStore(
        source_manifest_path,
        on_record=publisher.record_source if publisher is not None else None,
    )
    if args.mode == 'prepare':
        recovered = recover_failed_sources(StateStore(default_state), selected_sources)
        if recovered and persister:
            persister(state.path, 'flush')
    pipeline = SyncPipeline(
        source_provider=SdilejProvider(
            source_session, WhisperLanguageDetector(), catalog_selection=args.mode == "prepare",
        ),
        source_session=source_session,
        target_session=target_session,
        state=state,
        subtitle_queue=subtitle_queue,
        selected_sources=selected_sources,
    )
    if args.max_scan < args.limit:
        raise ValueError("--max-scan must be at least --limit")
    if args.mode == "prepare":
        deadline = (
            time.monotonic() + args.prepare_runtime_minutes * 60
            if args.prepare_runtime_minutes
            else None
        )
        pipeline.source_provider.prepare_deadline_monotonic = deadline
        deep_workers = deep_prepare_worker_count(args.prepare_workers)
        if args.prepare_workers > 1:
            pipeline.source_provider.fast_lane = True
            pipeline.source_provider.max_candidates = FAST_DISCOVERY_CANDIDATES
            pipeline.source_provider.discovery_timeout_seconds = (
                FAST_DISCOVERY_TIMEOUT_SECONDS
            )
        def new_prepare_pipeline(*, deep: bool) -> SyncPipeline:
            worker_session = open_source_session()
            return SyncPipeline(
                source_provider=SdilejProvider(
                    worker_session,
                    WhisperLanguageDetector(
                        model_name=os.environ.get("WHISPER_DEEP_MODEL") if deep else None,
                        deep_review=deep,
                    ),
                    max_candidates=None if deep else FAST_DISCOVERY_CANDIDATES,
                    discovery_timeout_seconds=(
                        DEEP_DISCOVERY_TIMEOUT_SECONDS if deep else FAST_DISCOVERY_TIMEOUT_SECONDS
                    ),
                    fast_lane=not deep,
                    catalog_selection=True,
                    prepare_deadline_monotonic=deadline,
                    allow_unresolved_fallback=deep,
                    discovery_throttle=pipeline.source_provider.discovery_throttle,
                ),
                source_session=worker_session,
                target_session=target_session,
                state=state,
                subtitle_queue=subtitle_queue,
                selected_sources=selected_sources,
            )

        upload_state = StateStore(default_state)
        backlog = exclude_uploaded_films(load_backlog(args.backlog), upload_state)
        publication = {"publisher": publisher} if publisher is not None else {}
        if not deep_workers:
            plan = prepare_source_lane(
                [pipeline],
                backlog,
                args.limit,
                max_scan=args.max_scan,
                deadline_monotonic=deadline,
                priority_film_ids=set(args.priority_film_id),
                **publication,
            )
        else:
            fast_pipelines = [pipeline] + [
                new_prepare_pipeline(deep=False)
                for _ in range(args.prepare_workers - deep_workers - 1)
            ]
            deep_limit = max(1, args.limit // args.prepare_workers)
            fast_limit = max(1, args.limit - deep_limit)
            priority_reviews = set(args.priority_film_id) | edition_reviews(
                backlog, state, upload_state, selected_sources,
            )
            fast_backlog = [film for film in backlog if film.cr_film_id not in priority_reviews]

            def prepare_deep_lane() -> list[dict]:
                # Slow-worker login belongs to this lane as well. A stalled
                # login must not delay the already authenticated fast worker.
                deep_pipelines = [new_prepare_pipeline(deep=True) for _ in range(deep_workers)]
                return prepare_source_lane(
                    deep_pipelines,
                    backlog,
                    deep_limit,
                    max_scan=args.max_scan,
                    deadline_monotonic=deadline,
                    deep_scan_only=True,
                    priority_film_ids=priority_reviews,
                    **publication,
                )

            with ThreadPoolExecutor(max_workers=2) as executor:
                fast_future = executor.submit(
                    prepare_source_lane,
                    fast_pipelines,
                    fast_backlog,
                    fast_limit,
                    max_scan=args.max_scan,
                    deadline_monotonic=deadline,
                    **publication,
                )
                deep_future = executor.submit(prepare_deep_lane)
                plan = fast_future.result() + deep_future.result()
        digest = write_plan(args.plan_out, plan)
        write_report(args.report_out, plan, digest)
        print(f"prepared={len(plan)} plan_sha={digest}")
        return 0
    if args.mode == "upload" and args.approved_plan_file:
        approved = json.loads(args.approved_plan_file.read_text(encoding="utf-8"))
        plan = approved["films"]
        digest = plan_sha(plan)
        if approved.get("plan_sha") != digest:
            raise ValueError("Approved plan file digest is invalid")
        if not args.approved_plan_sha:
            raise ValueError("--approved-plan-sha is required for upload")
        if args.approved_plan_sha != digest:
            raise ValueError("Approved plan SHA does not match the reviewed plan")
        if len(plan) != args.limit:
            raise ValueError("Approved plan size does not match --limit")
        pipeline.load_approved_plan(plan)
        print(f"approved_plan_loaded={len(plan)} plan_sha={digest}")
    else:
        backlog = load_backlog(args.backlog)
        plan = pipeline.build_plan(
            backlog,
            args.limit,
            max_scan=args.max_scan,
            verified_only=args.mode == "continuous",
        )
        digest = write_plan(args.plan_out, plan)
        write_report(args.report_out, plan, digest)
        print(f"planned={len(plan)} plan_sha={digest}")
    if args.mode == "plan":
        pipeline.selected_sources.compact()
        state.persist_external("flush")
        return 0
    if args.mode == "upload":
        if not args.approved_plan_sha:
            raise ValueError("--approved-plan-sha is required for upload")
        if args.approved_plan_sha != digest:
            raise ValueError("Approved plan SHA does not match the reviewed plan")
    session_pairs = [(source_session, target_session)]
    additional_workers = additional_worker_count(
        args.workers,
        len(plan),
        refill_enabled=args.mode == "continuous",
    )
    if additional_workers:
        # Every login pair performs several independent network requests. Doing
        # additional pairs serially can leave a multi-worker run idle for
        # minutes before the first target video is prepared.
        def login_worker_pair() -> tuple[object, object]:
            return (
                open_source_session(),
                login_prehrajto(target_email, target_password),
            )

        with ThreadPoolExecutor(max_workers=additional_workers) as executor:
            session_pairs.extend(
                executor.map(
                    lambda _index: login_worker_pair(),
                    range(additional_workers),
                )
            )
    refill_plan = None
    if args.mode == "continuous":
        def refill_plan() -> list[dict]:
            payload = (
                persister.read_remote_file("manifests/selected-sources.jsonl")
                if persister is not None
                else source_manifest_path.read_text(encoding="utf-8")
            )
            merged = pipeline.selected_sources.merge_jsonl(payload)
            if merged:
                print(f"verified_sources_refreshed={merged}", flush=True)
            return pipeline.build_plan(
                backlog,
                args.limit,
                max_scan=args.max_scan,
                verified_only=True,
            )

    try:
        pipeline.execute(
            plan,
            session_pairs=session_pairs,
            refill_plan=refill_plan,
        )
    finally:
        state.persist_external("flush")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
