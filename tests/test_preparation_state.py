import types
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import time
import gzip
import os
import select
import sys
from threading import Event, current_thread
import json
import subprocess

import pytest

from sdilej_to_prehrajto import cli
from sdilej_to_prehrajto.git_state import GitStatePersister
from sdilej_to_prehrajto.models import Candidate, Film, LanguageTier, MatchTier
from sdilej_to_prehrajto.pipeline import SyncPipeline
from sdilej_to_prehrajto.prehrajto import UploadResult
from sdilej_to_prehrajto.preparation_state import (
    PreparationPublisher,
    PreparationScanState,
    SourceUpdate,
    merge_scan_attempts,
    merge_source_rows,
    source_version,
)
from sdilej_to_prehrajto.ranking import discovery_policy
from sdilej_to_prehrajto.sdilej import DeepScanRequired
from sdilej_to_prehrajto.sources import SelectedSourceStore
from sdilej_to_prehrajto.state import StateStore
from sdilej_to_prehrajto.subtitles import SubtitleQueue


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *map(str, args)], text=True, stderr=subprocess.PIPE,
    ).strip()


SCAN = "state/source-scan.json"
MANIFEST = "manifests/selected-sources.jsonl"


def clone(origin, folder):
    git(folder.parent, "clone", "--depth", "1", origin.as_uri(), folder)
    git(folder, "config", "user.name", "Test CI")
    git(folder, "config", "user.email", "test-ci@example.test")
    return folder


@pytest.fixture
def preparation_repo(tmp_path):
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "--bare", "--initial-branch=main", origin)
    seed = clone(origin, tmp_path / "seed")
    for parent in ("state", "manifests"):
        (seed / parent).mkdir()
    (seed / SCAN).write_text('{"schema_version":1,"films":{}}\n')
    (seed / "state/sync.json").write_text('{"schema_version":1,"films":{}}\n')
    (seed / MANIFEST).touch()
    (seed / "unrelated.txt").write_text("preserve\n")
    git(seed, "add", ".")
    git(seed, "commit", "-m", "Initial fixture")
    git(seed, "push", "origin", "main")
    return origin


def test_new_scan_push_waits_for_verified_source_publication(
    tmp_path, monkeypatch, preparation_repo,
):
    producer = clone(preparation_repo, tmp_path / "producer")
    source_push_started = Event()
    release_source_push = Event()
    scan_push_started = Event()
    real_run = subprocess.run

    def intercept(command, *args, **kwargs):
        if command[:2] == ["git", "push"]:
            if current_thread().name == "_publish_sources":
                source_push_started.set()
                assert release_source_push.wait(5)
            elif current_thread().name == "_publish_scan":
                scan_push_started.set()
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr("sdilej_to_prehrajto.git_state.subprocess.run", intercept)
    with PreparationPublisher(producer, producer / SCAN, producer / MANIFEST) as publisher:
        sources = SelectedSourceStore(producer / MANIFEST, on_record=publisher.record_source)
        state = PreparationScanState(producer / SCAN, publisher)
        try:
            sources.record({"cr_film_id": 1, "source_id": "123"})
            assert source_push_started.wait(3)
            state.record_attempt(2, {"status": "source_deep_scan_needed"})
            assert not scan_push_started.wait(0.1)
        finally:
            release_source_push.set()
        assert scan_push_started.wait(3)

    assert json.loads(git(preparation_repo, "show", "main:" + MANIFEST))["source_id"] == "123"
    attempts = json.loads(git(preparation_repo, "show", "main:" + SCAN))["films"]["2"]["attempts"]
    assert attempts[-1]["status"] == "source_deep_scan_needed"


def test_fast_verified_source_reaches_single_uploader_while_deep_push_is_blocked(
    tmp_path, monkeypatch, preparation_repo,
):
    origin = preparation_repo
    producer = clone(origin, tmp_path / "producer")
    uploader = clone(origin, tmp_path / "uploader")

    scan_push_started = Event()
    unblock_scan_push = Event()
    source_pushed = Event()
    real_run = subprocess.run

    def intercept(cmd, *args, **kwargs):
        push = cmd[:2] == ["git", "push"]
        if push and current_thread().name == "_publish_scan":
            scan_push_started.set()
            assert unblock_scan_push.wait(10)
        result = real_run(cmd, *args, **kwargs)
        if push and current_thread().name == "_publish_sources" and result.returncode == 0:
            source_pushed.set()
        return result

    monkeypatch.setattr("sdilej_to_prehrajto.git_state.subprocess.run", intercept)
    slow = Film(1, "slow", "Slow Film", None, 2000, 100, "en")
    easy = Film(2, "easy", "Easy Film", None, 2000, 100, "en")
    verified = Candidate(
        "123", "https://sdilej.cz/123/easy.mkv", "Easy Film (2000) 1080p",
        size_bytes=4_000_000_000, duration_sec=6000, width=1920, height=1080,
        language_tier=LanguageTier.CZECH_AUDIO, audio_language="cs",
        language_probability=0.97, match_tier=MatchTier.STRONG,
    )

    class PrepProvider:
        def discover(self, film):
            if film is slow:
                raise DeepScanRequired("Expensive verification")
            assert film is easy
            return [verified]

    relays = []

    def relay(_target, _source, candidate, _name, _description, *, on_prepared, **_options):
        assert candidate.source_id == "123"
        relays.append(candidate.source_id)
        on_prepared("456", candidate.size_bytes)
        return UploadResult("456", candidate.size_bytes, candidate.size_bytes)

    monkeypatch.setattr("sdilej_to_prehrajto.pipeline.relay_upload", relay)
    monkeypatch.setattr("sdilej_to_prehrajto.pipeline.uploaded_video_id_by_name", lambda *_: None)

    def pipeline(root, source, state, manifest):
        return SyncPipeline(
            source_provider=source, source_session=object(), target_session=object(), state=state,
            selected_sources=manifest, subtitle_queue=SubtitleQueue(root / "plans/subtitles.jsonl"),
        )

    with PreparationPublisher(producer, producer / SCAN, producer / MANIFEST) as publisher:
        state = PreparationScanState(producer / SCAN, publisher)
        sources = SelectedSourceStore(producer / MANIFEST, on_record=publisher.record_source)
        prep = pipeline(producer, PrepProvider(), state, sources)
        try:
            assert prep.prepare_sources([slow], 1) == []
            assert scan_push_started.wait(3)
            assert not state.deep_scan_ready(1, selection_policy=discovery_policy(slow))
            assert json.loads(git(origin, "show", "main:" + SCAN))["films"] == {}

            with ThreadPoolExecutor(max_workers=1) as executor:
                selection = executor.submit(prep.prepare_sources, [slow, easy], 1)
                assert selection.result(timeout=3)[0]["selected"]["source_id"] == "123"
            assert source_pushed.wait(3)
            assert not unblock_scan_push.is_set()

            received = SelectedSourceStore(uploader / MANIFEST)
            received.merge_jsonl(GitStatePersister(uploader).read_remote_file(MANIFEST))
            target_state = uploader / "state/sync.json"
            upload = pipeline(uploader, object(), StateStore(
                target_state, on_persist=GitStatePersister(uploader),
            ), received)
            plan = upload.build_plan([slow, easy], 5, verified_only=True)
            assert [row["film"]["cr_film_id"] for row in plan] == [2]
            upload.execute(plan, session_pairs=[(object(), object())])
            restarted = pipeline(uploader, object(), StateStore(target_state), received)
            assert restarted.build_plan([slow, easy], 5, verified_only=True) == []
            assert restarted.state.snapshot(2)["upload"]["target_video_id"] == "456"
            assert relays == ["123"]
        finally:
            unblock_scan_push.set()

    restored = tmp_path / "restored"
    git(tmp_path, "clone", "--depth", "1", origin.as_uri(), restored)
    reloaded = StateStore(restored / SCAN)
    assert reloaded.deep_scan_ready(1, selection_policy=discovery_policy(slow))
    assert len(reloaded.snapshot(1)["attempts"]) == 1
    assert SelectedSourceStore(restored / MANIFEST).candidate(2).source_id == "123"
    assert StateStore(restored / "state/sync.json").snapshot(2)["upload"]["target_video_id"] == "456"
    assert (restored / "unrelated.txt").read_text() == "preserve\n"


def test_preparation_deltas_preserve_concurrent_receipts_and_newer_source():
    before = [
        {"cr_film_id": 1, "source_id": "existing", "updated_at": "2026-11-29T12:00:00+00:00",
         "upload_status": "success", "target_video_id": "901"},
        {"cr_film_id": 2, "source_id": "newer", "updated_at": "2026-11-29T12:00:00+00:00"},
    ]
    input_manifest = "".join(json.dumps(row) + "\n" for row in before)
    updates = {
        1: SourceUpdate(
            {"cr_film_id": 1, "source_id": "stale", "updated_at": "2026-11-29T13:00:00+00:00"},
            source_version(before[0]), 0,
        ),
        2: SourceUpdate(
            {"cr_film_id": 2, "source_id": "old", "updated_at": "2026-11-29T11:00:00+00:00"},
            source_version({}), 0,
        ),
        3: SourceUpdate(
            {"cr_film_id": 3, "source_id": "new", "updated_at": "2026-11-29T13:00:00+00:00"},
            source_version({}), 0,
        ),
    }
    merged, accepted = merge_source_rows(input_manifest, updates)
    assert list(map(json.loads, merged.splitlines())) == [*before, updates[3].row]
    assert accepted == {3}
    assert merge_source_rows(merged, updates) == (merged, {3})

    first = {"status": "source_deep_scan_needed", "attempted_at": "2026-11-29T11:00:00+00:00"}
    second = {"status": "source_deep_scan_failed", "attempted_at": "2026-11-29T12:00:00+00:00"}
    state = {"schema_version": 1, "films": {"1": {"attempts": [second], "previous_target_id": "901"}}}
    merged, resolved = merge_scan_attempts(json.dumps(state), {1: [first]}, {1: first["attempted_at"]})
    assert resolved == {1: [first, second]}
    assert json.loads(merged)["films"]["1"] == {"attempts": [first, second], "previous_target_id": "901"}
    assert merge_scan_attempts(merged, {1: [first]}, {}) == (merged, {})


def queue_handoff(state, film):
    state.record_attempt(film.cr_film_id, {
        "status": "source_deep_scan_needed",
        "selection_policy": discovery_policy(film),
    })


def test_unconfirmed_handoff_is_retried_after_producer_crash(tmp_path, preparation_repo):
    origin = preparation_repo
    producer = clone(origin, tmp_path / "failed-run")
    child = r"""
import sys
import time
from pathlib import Path
from sdilej_to_prehrajto.git_state import GitStatePersister
from sdilej_to_prehrajto.preparation_state import PreparationPublisher, PreparationScanState
from sdilej_to_prehrajto.ranking import SELECTION_POLICY

root = Path(sys.argv[1])
scan = root / "state/source-scan.json"
manifest = root / "manifests/selected-sources.jsonl"

def stall_before_push(*args, **kwargs):
    print("waiting-before-publication", flush=True)
    time.sleep(30)

GitStatePersister.publish_preparation_delta = stall_before_push
with PreparationPublisher(root, scan, manifest) as publisher:
    PreparationScanState(scan, publisher).record_attempt(1, {
        "status": "source_deep_scan_needed", "selection_policy": SELECTION_POLICY,
    })
"""
    process = subprocess.Popen(
        [sys.executable, "-c", child, str(producer)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    try:
        assert select.select([process.stdout], [], [], 5)[0]
        assert process.stdout.readline().strip() == "waiting-before-publication"
        assert json.loads(git(origin, "show", "main:" + SCAN))["films"] == {}
    finally:
        process.kill()
        process.communicate(timeout=5)

    film = Film(1, "slow", "Slow Film", None, 2000, 100, "en")
    restarted = clone(origin, tmp_path / "restarted")
    with PreparationPublisher(restarted, restarted / SCAN, restarted / MANIFEST) as publisher:
        state = PreparationScanState(restarted / SCAN, publisher)
        assert not state.deferred(1, selection_policy=discovery_policy(film))
        queue_handoff(state, film)
    recovered = StateStore(clone(origin, tmp_path / "recovered") / SCAN)
    assert recovered.deep_scan_ready(1, selection_policy=discovery_policy(film))
    assert len(recovered.snapshot(1)["attempts"]) == 1


def test_handoff_push_with_lost_response_is_idempotent(tmp_path, monkeypatch, preparation_repo):
    origin = preparation_repo
    producer = clone(origin, tmp_path / "producer")
    real_run = subprocess.run
    interrupted = Event()

    def intercept(cmd, *args, **kwargs):
        result = real_run(cmd, *args, **kwargs)
        if cmd[:2] == ["git", "push"] and not interrupted.is_set():
            assert result.returncode == 0
            interrupted.set()
            raise subprocess.TimeoutExpired(cmd, 15)
        return result

    monkeypatch.setattr("sdilej_to_prehrajto.git_state.subprocess.run", intercept)
    film = Film(1, "slow", "Slow Film", None, 2000, 100, "en")
    with PreparationPublisher(producer, producer / SCAN, producer / MANIFEST) as publisher:
        queue_handoff(PreparationScanState(producer / SCAN, publisher), film)
    assert interrupted.is_set()
    assert git(origin, "rev-list", "--count", "main") == "2"
    recovered = StateStore(clone(origin, tmp_path / "recovered") / SCAN)
    assert recovered.deep_scan_ready(1, selection_policy=discovery_policy(film))
    assert len(recovered.snapshot(1)["attempts"]) == 1


def test_concurrent_source_writer_cannot_be_overwritten(tmp_path, monkeypatch, preparation_repo):
    origin = preparation_repo
    producer = clone(origin, tmp_path / "producer")
    external = clone(origin, tmp_path / "external")
    real_run = subprocess.run
    raced = Event()

    def intercept(cmd, *args, **kwargs):
        if cmd[:2] == ["git", "push"] and not raced.is_set():
            raced.set()
            other = SelectedSourceStore(external / MANIFEST)
            other.record({"cr_film_id": 1, "source_id": "external"})
            git(external, "commit", "-am", "External source checkpoint")
            git(external, "push", "origin", "main")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr("sdilej_to_prehrajto.git_state.subprocess.run", intercept)
    with PreparationPublisher(producer, producer / SCAN, producer / MANIFEST) as publisher:
        sources = SelectedSourceStore(producer / MANIFEST, on_record=publisher.record_source)
        sources.record({"cr_film_id": 1, "source_id": "do-not-overwrite"})
        sources.record({"cr_film_id": 2, "source_id": "independent"})
    rows = [json.loads(line) for line in git(origin, "show", "main:" + MANIFEST).splitlines()]
    assert [(row["cr_film_id"], row["source_id"]) for row in rows] == [
        (1, "external"), (2, "independent"),
    ]


def test_normal_prepare_entry_publishes_without_rewriting_worktree(tmp_path, monkeypatch, preparation_repo):
    origin = preparation_repo
    producer = clone(origin, tmp_path / "producer")
    backlog = producer / "test-backlog.jsonl.gz"
    film = Film(2, "easy", "Easy Film", None, 2000, 100, "en")
    with gzip.open(backlog, "wt") as output:
        output.write(json.dumps(film.to_dict()) + "\n")
    candidate = Candidate(
        "123", "https://sdilej.cz/123/easy.mkv", "Easy Film (2000) 1080p",
        size_bytes=4_000_000_000, duration_sec=6000, width=1920, height=1080,
        language_tier=LanguageTier.CZECH_AUDIO, audio_language="cs",
        language_probability=0.97, match_tier=MatchTier.STRONG,
    )
    monkeypatch.setattr(cli, "REPO_ROOT", producer)
    monkeypatch.setenv("SDILEJ_EMAIL", "source@example.test")
    monkeypatch.setenv("SDILEJ_PASSWORD", "test")
    monkeypatch.setattr(cli, 'SessionPool', lambda *_: types.SimpleNamespace(session=lambda: object()))
    monkeypatch.setattr(cli, 'accounts_from_env', lambda: [])
    monkeypatch.setattr(cli.SdilejProvider, "discover", lambda *_args, **_kwargs: [candidate])
    monkeypatch.setattr(sys, "argv", ["sdilej-sync", "prepare", "--backlog", str(backlog),
                                      "--persist-git-state"])

    assert cli.main() == 0
    assert (producer / MANIFEST).read_text() == ""
    assert SelectedSourceStore(clone(origin, tmp_path / "consumer") / MANIFEST).candidate(2).source_id == "123"


@pytest.mark.parametrize("newer_local_handoff", [False, True])
def test_remote_scan_result_after_non_fast_forward_updates_running_producer(
    tmp_path, monkeypatch, preparation_repo, newer_local_handoff,
):
    origin = preparation_repo
    producer = clone(origin, tmp_path / "producer")
    other = clone(origin, tmp_path / "external")
    film = Film(1, "slow", "Slow Film", None, 2000, 100, "en")
    policy = discovery_policy(film)
    old = "2026-11-29T12:00:00+00:00"
    remote_time = "2026-11-29T12:10:00+00:00"
    new = "2026-11-29T12:20:00+00:00"
    local_times = iter([old, new])
    monkeypatch.setattr("sdilej_to_prehrajto.state.now_iso", lambda: next(local_times))
    ready_at = datetime.fromisoformat("2026-11-29T12:41:00+00:00")
    before_ready = datetime.fromisoformat("2026-11-29T12:39:59+00:00")

    first_started = Event()
    allow_first = Event()
    newer_push_started = Event()
    allow_newer = Event()
    first_rejected = Event()
    real_run = subprocess.run
    pushes = 0

    def intercept(cmd, *args, **kwargs):
        nonlocal pushes
        scan_push = cmd[:2] == ["git", "push"] and current_thread().name == "_publish_scan"
        if scan_push:
            pushes += 1
            if pushes == 1:
                first_started.set()
                assert allow_first.wait(10)
            if pushes == 3:
                newer_push_started.set()
                assert allow_newer.wait(10)
        result = real_run(cmd, *args, **kwargs)
        if scan_push and pushes == 1 and result.returncode != 0:
            first_rejected.set()
        return result

    monkeypatch.setattr("sdilej_to_prehrajto.git_state.subprocess.run", intercept)

    def wait_for_latest(state, stamp):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            latest = state.snapshot(1)["attempts"][-1]
            if latest["attempted_at"] == stamp:
                return latest
            time.sleep(0.01)
        pytest.fail("The running preparation state did not adopt the durable scan result")

    with PreparationPublisher(producer, producer / SCAN, producer / MANIFEST) as publisher:
        running = PreparationScanState(producer / SCAN, publisher)
        try:
            queue_handoff(running, film)
            assert first_started.wait(3)
            remote_attempt = {
                "attempted_at": remote_time,
                "selection_policy": policy,
                "status": "source_deep_scan_failed",
            }
            (other / SCAN).write_text(json.dumps({
                "schema_version": 1, "films": {"1": {"attempts": [remote_attempt]}},
            }))
            git(other, "commit", "-am", "Concurrent deep result")
            git(other, "push", "origin", "main")
            if newer_local_handoff:
                queue_handoff(running, film)
            allow_first.set()
            assert first_rejected.wait(3)

            if newer_local_handoff:
                assert newer_push_started.wait(5)
                assert running.snapshot(1)["attempts"][-1]["attempted_at"] == new
                assert not running.deep_scan_ready(1, selection_policy=policy, at=ready_at)
            else:
                assert wait_for_latest(running, remote_time) == remote_attempt
                assert not running.deep_scan_ready(1, selection_policy=policy, at=before_ready)
                assert running.deep_scan_ready(1, selection_policy=policy, at=ready_at)
                assert running.deferred(1, selection_policy=policy, at=ready_at)
        finally:
            allow_first.set()
            allow_newer.set()

    reloaded = StateStore(clone(origin, tmp_path / "reloaded") / SCAN)
    assert running.deep_scan_ready(1, selection_policy=policy, at=ready_at)
    assert running.snapshot(1)["attempts"][-1] == reloaded.snapshot(1)["attempts"][-1]
    assert reloaded.snapshot(1)["attempts"][-1]["attempted_at"] == (
        new if newer_local_handoff else remote_time
    )
