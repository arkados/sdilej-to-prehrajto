import types
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from sdilej_to_prehrajto.cli import (
    DEEP_DISCOVERY_TIMEOUT_SECONDS,
    MAX_PREPARE_WORKERS,
    MAX_UPLOAD_WORKERS,
    parser,
    main,
    additional_worker_count,
    deep_prepare_worker_count,
    edition_reviews,
    exclude_uploaded_films,
    prepare_source_batch,
    prepare_source_lane,
)
from sdilej_to_prehrajto.models import Film
from sdilej_to_prehrajto.ranking import discovery_policy
from sdilej_to_prehrajto.state import StateStore
from sdilej_to_prehrajto.sources import SelectedSourceStore


def test_upload_default_is_one_worker(monkeypatch):
    monkeypatch.delenv("UPLOAD_WORKERS", raising=False)
    assert MAX_UPLOAD_WORKERS == 1
    assert parser().parse_args(["upload"]).workers == 1
    assert additional_worker_count(1, 50, refill_enabled=True) == 0


def test_preparation_does_not_require_target_credentials_or_login(tmp_path, monkeypatch):
    import sdilej_to_prehrajto.cli as cli

    monkeypatch.setattr(cli, 'REPO_ROOT', tmp_path)
    monkeypatch.setenv('SDILEJ_EMAIL', 'source@example.test')
    monkeypatch.setenv('SDILEJ_PASSWORD', 'test-source')
    monkeypatch.delenv('PREHRAJTO_EMAIL', raising=False)
    monkeypatch.delenv('PREHRAJTO_PASSWORD', raising=False)
    monkeypatch.setattr(cli, 'SessionPool', lambda *_: types.SimpleNamespace(session=lambda: object()))
    monkeypatch.setattr(cli, 'accounts_from_env', lambda: [])
    monkeypatch.setattr(cli, 'login_prehrajto', lambda *_: pytest.fail('Source preparation must not log into the target'))
    monkeypatch.setattr(cli, 'load_backlog', lambda *_: [Film(1, 'film', 'Film', None, 2000, 90, 'en')])

    def prepare(pipelines, *_args, **_kwargs):
        assert pipelines[0].target_session is None
        return []

    monkeypatch.setattr(cli, 'prepare_source_lane', prepare)
    monkeypatch.setattr('sys.argv', ['sdilej-sync', 'prepare', '--limit', '1',
                                    '--plan-out', str(tmp_path / 'plan.json'),
                                    '--report-out', str(tmp_path / 'report.md')])
    assert cli.main() == 0


@pytest.mark.parametrize("workers", [0, 2, 3, 4, 6])
@pytest.mark.parametrize("via_env", [False, True])
@pytest.mark.parametrize("mode", ["upload", "continuous"])
def test_upload_rejects_workers_outside_limit(monkeypatch, workers, via_env, mode):
    monkeypatch.delenv("UPLOAD_WORKERS", raising=False)
    monkeypatch.setenv("CONTINUOUS_ENABLED", "true")
    args = ["sdilej-sync", mode]
    if via_env:
        monkeypatch.setenv("UPLOAD_WORKERS", str(workers))
    else:
        args += ["--workers", str(workers)]
    monkeypatch.setattr("sys.argv", args)
    with pytest.raises(ValueError, match="--workers must be between 1 and 1"):
        main()


@pytest.mark.parametrize("workflow", ["continuous.yml", "pilot-upload.yml"])
def test_upload_workflows_enforce_one_worker_and_share_concurrency(workflow):
    content = (Path(__file__).parents[1] / ".github/workflows" / workflow).read_text()
    assert 'UPLOAD_WORKERS: "1"' in content
    assert "group: sdilej-to-prehrajto-target-transfer" in content
    assert "cancel-in-progress: false" in content


def test_empty_plan_does_not_create_additional_workers() -> None:
    assert additional_worker_count(4, 0) == 0
    assert additional_worker_count(4, 1) == 0
    assert additional_worker_count(4, 4) == 3
    assert additional_worker_count(6, 6) == 5
    assert additional_worker_count(6, 0, refill_enabled=True) == 0
    assert additional_worker_count(6, 1, refill_enabled=True) == 5


def test_preparation_supports_six_independent_workers() -> None:
    assert MAX_PREPARE_WORKERS == 6


def test_preparation_reserves_three_workers_for_deep_queue() -> None:
    assert deep_prepare_worker_count(1) == 0
    assert deep_prepare_worker_count(2) == 1
    assert deep_prepare_worker_count(4) == 3
    assert deep_prepare_worker_count(6) == 3
    assert DEEP_DISCOVERY_TIMEOUT_SECONDS == 900


def test_prepare_backlog_excludes_already_uploaded_films(tmp_path) -> None:
    state = StateStore(tmp_path / "sync.json")
    state.record_success(1, {"target_video_id": "777"})
    films = [
        Film(1, "uploaded", "Uploaded", None, 2000, 90, "en"),
        Film(2, "pending", "Pending", None, 2001, 90, "en"),
    ]

    pending = exclude_uploaded_films(films, state)

    assert [film.cr_film_id for film in pending] == [2]


def test_documented_editions_are_automatically_reviewed_once_per_policy(tmp_path):
    films = [
        Film(21907, "lion", "Lev v zimě", None, 1968, 134, "en"),
        Film(34298, "friends", "Moji přátelé", None, 1975, 140, "it"),
    ]
    sources = SelectedSourceStore(tmp_path / "sources.jsonl")
    scan = StateStore(tmp_path / "scan.json")
    uploads = StateStore(tmp_path / "uploads.json")
    for film in films:
        sources.record({
            "cr_film_id": film.cr_film_id, "source_id": str(film.cr_film_id),
            "source_url": f"https://sdilej.cz/{film.cr_film_id}/film.mkv",
            "source_status": "verified",
        })
    uploads.record_prepared(34298, "700", 1000)
    scan.record_attempt(21907, {
        "status": "no_acceptable_source", "selection_policy": "old-policy",
    })

    assert edition_reviews(films, scan, uploads, sources) == {21907}

    scan.record_attempt(21907, {
        "status": "no_acceptable_source", "selection_policy": discovery_policy(films[0]),
    })
    assert edition_reviews(films, scan, uploads, sources) == set()


def test_prepare_workers_search_disjoint_backlog_slices(tmp_path) -> None:
    calls = []

    class Pipeline:
        def __init__(self, worker: int):
            self.worker = worker
            self.state = StateStore(tmp_path / "scan.json")
            self.selected_sources = SelectedSourceStore(tmp_path / "sources.jsonl")

        def prepare_sources(
            self, films, limit, *, max_scan, deadline_monotonic
        ):
            calls.append(
                (
                    self.worker,
                    [film.cr_film_id for film in films],
                    limit,
                    max_scan,
                    deadline_monotonic,
                )
            )
            return [{"worker": self.worker, "film": film.cr_film_id} for film in films[:limit]]

    films = [
        Film(film_id, f"film-{film_id}", f"Film {film_id}", None, 2000, 90, "en")
        for film_id in range(1, 7)
    ]

    rows = prepare_source_batch(
        [Pipeline(0), Pipeline(1)],
        films,
        4,
        max_scan=20,
        deadline_monotonic=123.0,
    )

    assert sorted(calls) == [
        (0, [1, 3, 5], 2, 20, 123.0),
        (1, [2, 4, 6], 2, 20, 123.0),
    ]
    assert {row["film"] for row in rows} == {1, 2, 3, 4}


def test_deep_retries_rotate_after_cooldown_and_checkpoint_reload(
    tmp_path, monkeypatch
) -> None:
    scan_path = tmp_path / "scan.json"
    manifest_path = tmp_path / "sources.jsonl"
    legacy_ids = [1, 2, 3, 4, 5]
    waiting_ids = [11, 12, 13, 14]
    films = [
        Film(film_id, f"film-{film_id}", f"Film {film_id}", None, 2000, 90, "en")
        for film_id in [*legacy_ids, *waiting_ids, 90, 91]
    ]
    sources = SelectedSourceStore(manifest_path)
    for film_id in legacy_ids:
        sources.record({
            "cr_film_id": film_id, "source_status": "verified",
            "source_id": str(film_id), "source_url": f"https://example.test/{film_id}",
        })

    start = datetime(2026, 11, 29, 8, tzinfo=UTC)
    clock = start - timedelta(hours=3)
    monkeypatch.setattr("sdilej_to_prehrajto.state.now_iso", lambda: clock.isoformat())
    scan = StateStore(scan_path)

    def record(film, status):
        scan.record_attempt(film.cr_film_id, {
            "selection_policy": discovery_policy(film), "status": status,
        })

    for film in films:
        if film.cr_film_id in waiting_ids:
            record(film, "source_deep_scan_failed")
    clock = start - timedelta(hours=1)
    for film in films:
        if film.cr_film_id in legacy_ids:
            record(film, "source_deep_scan_failed")
    clock = start - timedelta(minutes=5)
    record(films[-2], "source_deep_scan_failed")
    record(films[-1], "source_deep_scan_needed")

    real_deep_scan_ready = StateStore.deep_scan_ready

    def deep_scan_ready(self, film_id, *, selection_policy):
        return real_deep_scan_ready(self, film_id, selection_policy=selection_policy, at=clock)

    monkeypatch.setattr(StateStore, "deep_scan_ready", deep_scan_ready)

    class Pipeline:
        def __init__(self):
            self.state = scan
            self.selected_sources = SelectedSourceStore(manifest_path)

        def prepare_sources(self, backlog, _limit, *, max_scan, **kwargs):
            reviewed = []
            for film in backlog:
                film_id = film.cr_film_id
                explicit = film_id in kwargs.get("review_film_ids", set())
                if explicit or scan.deep_scan_ready(film_id, selection_policy=discovery_policy(film)):
                    reviewed.append(film_id)
                    record(film, "source_deep_scan_failed")
                    if len(reviewed) == max_scan:
                        break
            return reviewed

    def check_pass(*, budget, priority_ids=None):
        nonlocal scan
        scan = StateStore(scan_path)
        return prepare_source_batch(
            [Pipeline()], films, 5, max_scan=budget,
            deadline_monotonic=None, deep_scan_only=True, priority_film_ids=priority_ids,
        )

    clock = start
    assert check_pass(budget=3, priority_ids={90}) == [90, 91, 11]
    assert not scan.deep_scan_ready(90, selection_policy=discovery_policy(films[-2]))
    clock += timedelta(minutes=31)
    assert check_pass(budget=2) == [12, 13]
    clock += timedelta(minutes=31)
    assert check_pass(budget=2) == [14, 1]
    clock += timedelta(minutes=31)
    assert check_pass(budget=2) == [2, 3]
    clock += timedelta(minutes=31)
    assert check_pass(budget=2) == [4, 5]
    clock += timedelta(minutes=31)
    assert check_pass(budget=2) == [11, 90]


def test_explicit_deep_review_stays_queued_through_source_cooldown(tmp_path, monkeypatch):
    from sdilej_to_prehrajto.pipeline import SyncPipeline
    from sdilej_to_prehrajto.sdilej import DiscoveryBackoffActive
    from sdilej_to_prehrajto.subtitles import SubtitleQueue

    class Provider:
        visits = 0
        empty_reason = "no_search_results"

        def discover(self, film):
            assert film.cr_film_id == 12
            self.visits += 1
            if self.visits == 1:
                raise DiscoveryBackoffActive("Shared source cooldown exceeds discovery budget")
            return []

    clock = [0.0]
    monkeypatch.setattr("sdilej_to_prehrajto.cli.time.monotonic", lambda: clock[0])

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr("sdilej_to_prehrajto.cli.time.sleep", advance)
    film = Film(12, "film", "Film", None, 2000, 90, "en")
    provider = Provider()
    state = StateStore(tmp_path / "scan.json")
    state.record_attempt(12, {
        "status": "source_deep_scan_failed", "selection_policy": discovery_policy(film),
    })
    pipeline = SyncPipeline(
        source_provider=provider, source_session=None, target_session=None, state=state,
        subtitle_queue=SubtitleQueue(tmp_path / "subtitles.jsonl"),
        selected_sources=SelectedSourceStore(tmp_path / "manifest.jsonl"),
    )

    assert prepare_source_lane(
        [pipeline], [film], 1, max_scan=1, deadline_monotonic=12,
        deep_scan_only=True, priority_film_ids={12},
    ) == []
    assert provider.visits == 2
    assert [attempt["status"] for attempt in state.snapshot(12)["attempts"]] == [
        "source_deep_scan_failed", "no_acceptable_source",
    ]


def test_prepare_lane_flushes_only_when_lane_stops(monkeypatch) -> None:
    class Counter:
        def __init__(self):
            self.calls = 0

        def compact(self):
            self.calls += 1

        def persist_external(self, event):
            assert event == "flush"
            self.calls += 1

    class Pipeline:
        def __init__(self):
            self.selected_sources = Counter()
            self.state = Counter()
            self.prepares = 0

        def prepare_sources(self, _films, _limit, **_kwargs):
            self.prepares += 1
            return []

    pipeline = Pipeline()
    clock = iter([0.0, 0.0, 11.0])
    monkeypatch.setattr(
        "sdilej_to_prehrajto.cli.time.monotonic", lambda: next(clock)
    )
    monkeypatch.setattr("sdilej_to_prehrajto.cli.time.sleep", lambda _seconds: None)

    result = prepare_source_lane(
        [pipeline],
        [],
        1,
        max_scan=1,
        deadline_monotonic=10.0,
    )

    assert result == []
    assert pipeline.prepares == 2
    assert pipeline.selected_sources.calls == 1
    assert pipeline.state.calls == 1
