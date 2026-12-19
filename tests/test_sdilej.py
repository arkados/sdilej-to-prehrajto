from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from threading import Event

import pytest
import requests
import traceback

from sdilej_to_prehrajto.git_state import GitStatePersister
from sdilej_to_prehrajto.language import AudioSampleError, LanguageDetectionError, WhisperLanguageDetector
from sdilej_to_prehrajto.models import Candidate, Film, LanguageTier
from sdilej_to_prehrajto.pipeline import SyncPipeline
from sdilej_to_prehrajto.ranking import SELECTION_POLICY, discovery_policy, rank_candidates
from sdilej_to_prehrajto.sdilej import (
    DeepScanRequired,
    DiscoveryBackoffActive,
    DiscoveryThrottle,
    PremiumRequiredError,
    SdilejError,
    SdilejProvider,
    audio_language_hint,
    parse_detail_html,
    parse_search_html,
    parse_size,
    slugify,
)

from sdilej_to_prehrajto.sources import SelectedSourceStore
from sdilej_to_prehrajto.state import StateStore
from sdilej_to_prehrajto.subtitles import SubtitleQueue


SEARCH_HTML = """
<div class="videobox">
  <a class="webm-hover" href="https://sdilej.cz/32460472/angelika.mkv"
     title="Angelika 3 Angelika a král (1966) 4K CZ mkv"></a>
  <p>6.2GB / Délka: 01:40:05 / 4K</p>
</div>
<div class="videobox">
  <a href="https://sdilej.cz/34064695/book.epub" title="Book epub"></a>
  <p>382KB</p>
</div>
"""


@pytest.mark.parametrize("verified", [False, True])
def test_discovery_rechecks_legacy_source_missing_from_search(monkeypatch, verified):
    provider = SdilejProvider(object(), None)
    film = Film(1, "film", "Example Film", None, 2000, 100, "en")
    previous = Candidate("10", "https://sdilej.cz/10/film.mkv", "Example Film (2000).mkv",
                         duration_sec=6000, width=1920, height=1080)
    checked = []
    monkeypatch.setattr(provider, "search_by_quality", lambda _query: [])

    def verify(verified_film, candidate):
        assert verified_film is film
        checked.append(candidate.source_id)
        return candidate if verified else None

    monkeypatch.setattr(provider, "_verify_candidate", verify)

    assert provider.discover(film, previous_source=previous) == ([previous] if verified else [])
    assert checked == ["10"]


@pytest.mark.parametrize("independent_session", [False, True])
@pytest.mark.parametrize("status", [429, 500, 522])
def test_http_failure_is_retryable_and_redacted(independent_session, status):
    response = requests.Response()
    response.status_code = status
    response.url = "https://sdilej.cz/search?session=private-token"
    class Session:
        def get(self, *_args, **_kwargs):
            return response
    session = Session()
    provider = SdilejProvider(session, None, request_gap_seconds=0)
    with pytest.raises(SdilejError, match=f"HTTP {status}") as caught:
        provider._get(response.url, session=session if independent_session else None)
    assert not caught.value.permanent
    assert "private-token" not in "".join(traceback.format_exception(caught.value))


def test_search_rejects_successful_http_challenge_page(monkeypatch):
    provider = SdilejProvider(FakeSession(), None)
    monkeypatch.setattr(provider, "_get", lambda _url, **_kwargs: FakeResponse("<h1>Checking your browser</h1>"))
    with pytest.raises(SdilejError, match="Unrecognized search response"):
        provider.search_by_quality("Film")


def test_empty_results_shell_is_an_inconclusive_search_without_shared_backoff(monkeypatch):
    # Since 12 Dec 2026 Sdilej.cz answers many searches from Forpsi with the
    # normal layout and an empty results container, even for Pelisky or
    # Titanic. Without the explicit notice the page is not proof of a miss.
    html = (
        "<title>Pelisky 1999 online | Sdilej.cz</title>"
        '<select class="sj-select-input">'
        '<option value="/q/s/-6" selected>Vše</option>'
        '<option value="/q/s/-6-4k">4K</option></select>'
        '<div class="row post"><style>.x{}</style></div>'
    )
    throttle = DiscoveryThrottle()
    provider = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    monkeypatch.setattr(provider, "_get", lambda _url, **_kwargs: FakeResponse(html))
    with pytest.raises(SdilejError, match="empty without a no-results notice") as caught:
        provider.search_by_quality("Pelisky 1999")
    assert not caught.value.permanent
    # One refused query must not pause the other discovery workers.
    assert throttle.search_failures == 0
    assert throttle.retry_after == 0.0


def test_streak_of_empty_result_shells_pauses_every_search_worker(monkeypatch):
    # On a fixed server address (Forpsi since 19 Dec 2026, no fresh runner
    # IP per run) Sdilej keeps answering every search with an empty shell
    # while it is being searched. Workers that kept searching held the block
    # in place for hours; a streak must pause all of them instead.
    clock = [100.0]
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])
    shell = (
        '<select class="sj-select-input"><option value="/q/s/-6-4k">4K</option></select>'
        '<div class="row post"></div>'
    )
    throttle = DiscoveryThrottle()
    provider = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    monkeypatch.setattr(provider, "_get", lambda _url, **_kwargs: FakeResponse(shell))
    for _ in range(2):
        with pytest.raises(SdilejError):
            provider.search_by_quality("Film")
    assert throttle.retry_after == 0.0
    with pytest.raises(SdilejError):
        provider.search_by_quality("Film")
    assert throttle.retry_after - clock[0] == 900
    for _ in range(3):
        with pytest.raises(SdilejError):
            provider.search_by_quality("Film")
    assert throttle.retry_after - clock[0] == 1800
    for _ in range(9):
        with pytest.raises(SdilejError):
            provider.search_by_quality("Film")
    assert throttle.retry_after - clock[0] == 3600
    # A search with real rows ends the streak and the escalation.
    clock[0] = throttle.retry_after + 1
    throttle.search_succeeded(clock[0])
    assert (throttle.empty_shells, throttle.shell_backoffs) == (0, 0)


def test_explicit_no_results_notice_is_an_empty_search(monkeypatch):
    html = (
        '<select class="sj-select-input"><option value="/q/s/-6-4k">4K</option></select>'
        '<div class="row post"><p>Na tvůj dotaz jsme nic nenašli. Ale nevěš hlavu!</p></div>'
    )
    provider = SdilejProvider(FakeSession(), None)
    monkeypatch.setattr(provider, "_get", lambda _url, **_kwargs: FakeResponse(html))
    assert provider.search_by_quality("Missing film") == []


def test_discovery_workers_share_request_spacing(monkeypatch):
    clock = [100.0]
    waits = []
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", sleep)
    throttle = DiscoveryThrottle()
    first = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    second = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    first.search_by_quality("Film")
    second.search_by_quality("Film")
    assert waits == [2.0]


def test_search_gap_spaces_search_pages_of_all_workers_but_not_details(monkeypatch):
    # On Forpsi two workers searching at the 2 s request gap got the server
    # address blocked by Sdilej within minutes (19 Dec 2026).
    clock = [100.0]
    waits = []
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", sleep)
    monkeypatch.setenv("SDILEJ_SEARCH_GAP_SECONDS", "15")
    throttle = DiscoveryThrottle()
    first = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    second = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    first.search_by_quality("Film")
    first._get("https://sdilej.cz/10/film.mkv")
    second.search_by_quality("Film")
    assert waits == [2.0, 13.0]
    monkeypatch.delenv("SDILEJ_SEARCH_GAP_SECONDS")
    hosted = SdilejProvider(FakeSession(), None, discovery_throttle=DiscoveryThrottle())
    assert hosted.search_gap_seconds == 0


def test_unrecognized_search_backs_off_all_discovery_workers(monkeypatch):
    clock = [100.0]
    waits = []
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])
    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", sleep)
    class BrokenSession(FakeSession):
        def get(self, *_args, **_kwargs):
            return FakeResponse("<h1>Search temporarily unavailable</h1>")
    throttle = DiscoveryThrottle()
    broken = SdilejProvider(BrokenSession(), None, discovery_throttle=throttle)
    healthy = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    for _ in range(5):
        with pytest.raises(SdilejError, match="Unrecognized search response"):
            broken.search_by_quality("Film")
    healthy.search_by_quality("Film")
    assert waits == [60.0, 120.0, 240.0, 300.0, 300.0]
    assert throttle.search_failures == 0
    with pytest.raises(SdilejError):
        broken.search_by_quality("Film")
    assert throttle.retry_after - clock[0] == 60
    # Approved transfer detail refreshes must not wait behind discovery backoff.
    before = list(waits)
    healthy._get("https://sdilej.cz/10/film.mkv", session=FakeSession())
    assert waits == before


def test_search_cooldown_does_not_block_detail_requests(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])
    provider = SdilejProvider(FakeSession(), None)
    provider.discovery_throttle.search_failed()
    provider.discovery_throttle.last_request = clock[0]
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", sleep)
    provider._get("https://sdilej.cz/10/film.mkv")
    assert waits == [2.0]
    provider.search_by_quality("Film")
    assert waits == [2.0, 58.0]


def test_deep_discovery_verifies_previous_source_during_search_cooldown(monkeypatch):
    provider = SdilejProvider(
        FakeSession(), FakeDetector(), allow_unresolved_fallback=True,
        media_probe=lambda _url: {}, request_gap_seconds=0,
    )
    provider.discovery_throttle.search_failed()
    monkeypatch.setattr(
        provider, "search_by_quality",
        lambda _query: pytest.fail("Known source should not wait for a paused search"),
    )
    film = Film(1, "film", "Film", None, 2000, 100, "en")
    previous = Candidate("20", "https://sdilej.cz/20/film-hd.mkv", "Film (2000).mkv",
                         size_bytes=3_000_000_000, duration_sec=6000, width=1280, height=720)
    assert rank_candidates(provider.discover(film, previous_source=previous))[0].source_id == "20"


def test_explicit_empty_search_is_valid_and_resets_failure_streak(monkeypatch):
    provider = SdilejProvider(FakeSession(), None)
    provider.discovery_throttle.search_failures = 3
    monkeypatch.setattr(provider, "_get", lambda _url, **_kwargs: FakeResponse("Na tvůj dotaz jsme nic nenašli"))
    assert provider.search_by_quality("Missing film") == []
    assert provider.discovery_throttle.search_failures == 0


@pytest.mark.parametrize("title", ["The Razor's Edge", "The Razor’s Edge"])
def test_slug_joins_letters_separated_by_apostrophes(title):
    assert slugify(title) == "the-razors-edge"


def test_deep_discovery_keeps_verified_local_title_when_alias_search_fails(monkeypatch):
    provider = SdilejProvider(
        FakeSession(), FakeDetector(), allow_unresolved_fallback=True,
        media_probe=lambda _url: {}, request_gap_seconds=0,
    )
    film = Film(1, "film", "Film", "Original title", 2000, 100, "en")
    search = provider.search_by_quality

    def search_with_broken_alias(query):
        if query == "Original title":
            raise SdilejError("Unrecognized search response")
        return search(query)

    monkeypatch.setattr(provider, "search_by_quality", search_with_broken_alias)
    assert rank_candidates(provider.discover(film))[0].source_id == "20"

    provider.max_candidates = 3
    with pytest.raises(DeepScanRequired, match="search variant failed"):
        provider.discover(film)

    provider.max_candidates = None
    monkeypatch.setattr(provider, "_verify_candidate", lambda *_args: None)
    with pytest.raises(SdilejError, match="Unrecognized search response"):
        provider.discover(film)


def test_deep_scan_does_not_treat_failed_verification_as_empty(monkeypatch):
    provider = SdilejProvider(FakeSession(), None, allow_unresolved_fallback=True, request_gap_seconds=0)
    def fail(*_args):
        raise LanguageDetectionError("sample unavailable")
    monkeypatch.setattr(provider, "_verify_candidate", fail)
    with pytest.raises(SdilejError, match="verification failed"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))


DETAIL_HTML = """
<h1>Angelika 3 Angelika a král (1966) 4K h265 AC3 5.1 CZ.mkv</h1>
<div>Velikost 6.2 GB</div><div>Délka 01:40:05</div>
<div>Rozlišení 3840x1632</div>
<a href="https://data8.sdilej.cz/sdilej_profi.php?id=32460472&amp;session=secret">Stáhnout<span>rychle</span></a>
<script>var src="https://stream2.sdilej.cz/sdilej_profi.php?id=32460472&amp;stream=1&amp;session=secret";</script>
"""


def test_search_parser_reads_quality_size_and_runtime() -> None:
    rows = parse_search_html(SEARCH_HTML, "Angelika a král 1966")
    assert len(rows) == 1
    assert rows[0].source_id == "32460472"
    assert rows[0].size_bytes == 6_200_000_000
    assert rows[0].duration_sec == 6005
    assert (rows[0].width, rows[0].height) == (3840, 2160)


def test_size_parser_does_not_treat_gbr_country_code_as_gigabytes() -> None:
    page_text = "Network (1976 GBR) Velikost 1.8 GB"

    assert parse_size(page_text) == 1_800_000_000


def test_detail_parser_uses_original_metadata_and_fast_link() -> None:
    candidate = Candidate("32460472", "https://sdilej.cz/32460472/x", "x")
    result = parse_detail_html(DETAIL_HTML, candidate)
    assert (result.width, result.height) == (3840, 1632)
    assert result.duration_sec == 6005
    assert result.filename.endswith("CZ.mkv")
    assert "sdilej_profi.php" in result.download_url
    assert "stream=1" in result.sample_url


def test_detail_parser_rejects_nonpremium_button() -> None:
    candidate = Candidate("1", "https://sdilej.cz/1/x", "x")
    html = '<h1>x.mkv</h1><a href="/cenik">Stáhnout rychle</a>'

    with pytest.raises(PremiumRequiredError, match="premium"):
        parse_detail_html(html, candidate)


def test_detail_without_player_samples_authenticated_original() -> None:
    candidate = Candidate("1", "https://sdilej.cz/1/film.mkv", "Film")
    detail = '<h1>Film.mkv</h1><a href="https://data8.sdilej.cz/sdilej_profi.php?id=1&amp;session=test">Stáhnout rychle</a>'
    result = parse_detail_html(detail, candidate)
    assert result.sample_url == result.download_url
    assert result.sample_url == "https://data8.sdilej.cz/sdilej_profi.php?id=1&session=test"


@pytest.mark.parametrize("detail", ["<h1>File unavailable</h1>", "<h1>Checking your browser</h1>", "<h1>Film.mkv</h1>"])
def test_missing_download_does_not_imply_account_wide_premium_failure(detail):
    candidate = Candidate("1", "https://sdilej.cz/1/film.mkv", "Film")
    with pytest.raises(SdilejError, match="source_id=1") as error:
        parse_detail_html(detail, candidate)
    assert not isinstance(error.value, PremiumRequiredError)


class FakeResponse:
    def __init__(self, text: str):
        self.text = text

    def raise_for_status(self) -> None:
        pass


class FakeSession:
    def __init__(self):
        self.seen_urls = []

    def get(self, url: str, **_kwargs) -> FakeResponse:
        self.seen_urls.append(url)
        if "/s/" in url:
            return FakeResponse(
                """
                <div class="videobox"><a href="/10/film-4k.mkv" title="Film (2000) 4K"></a>
                <p>15GB / Délka 01:40:00 / 4K</p></div>
                <div class="videobox"><a href="/20/film-hd.mkv" title="Film (2000) 720p"></a>
                <p>3GB / Délka 01:40:00 / 720p</p></div>
                <div class="videobox"><a href="/30/film-sd.mkv" title="Film (2000) 480p"></a>
                <p>1GB / Délka 01:40:00 / 480p</p></div>
                """
            )
        source_id = url.split("/")[3]
        width = {"10": "3840x2160", "20": "1280x720", "30": "854x480"}[source_id]
        return FakeResponse(
            f"""
            <h1>Film (2000).mkv</h1><div>Délka 01:40:00</div><div>{width}</div>
            <a href="https://data.sdilej.cz/sdilej_profi.php?id={source_id}">Stáhnout rychle</a>
            <script>https://stream2.sdilej.cz/sdilej_profi.php?id={source_id}&amp;stream=1</script>
            """
        )


class FakeDetector:
    def __init__(self):
        self.seen: list[str] = []

    def detect(self, url: str) -> tuple[str, float]:
        self.seen.append(url)
        return ("cs", 0.99) if "id=20" in url else ("en", 0.99)


def test_429_honors_retry_after_for_all_discovery_without_late_success_reset(monkeypatch):
    clock = [100.0]
    waits = []
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", sleep)
    throttle = DiscoveryThrottle()

    class LimitedSession(FakeSession):
        def get(self, url, **_kwargs):
            response = requests.Response()
            response.url = url
            response.status_code = 429
            response.headers["Retry-After"] = "420"
            return response

    limited = SdilejProvider(LimitedSession(), None, discovery_throttle=throttle)

    class LateSession(FakeSession):
        def get(self, url, **kwargs):
            with pytest.raises(SdilejError, match="HTTP 429"):
                limited._get("https://sdilej.cz/10/film.mkv")
            return super().get(url, **kwargs)

    late = SdilejProvider(LateSession(), None, discovery_throttle=throttle)
    healthy = SdilejProvider(FakeSession(), None, discovery_throttle=throttle)
    film = Film(1, "film", "Film", None, 2000, 100, "en")
    fast = SdilejProvider(
        FakeSession(), None, discovery_throttle=throttle, fast_lane=True,
        max_candidates=3, discovery_timeout_seconds=90,
    )

    assert late.search_by_quality("Film")
    assert throttle.search_failures == 1
    with pytest.raises(DiscoveryBackoffActive):
        fast.discover(film)
    assert fast.session.seen_urls == []
    healthy._get("https://sdilej.cz/10/film.mkv")
    assert waits == [2.0, 420.0]
    healthy.search_by_quality("Film")
    assert waits == [2.0, 420.0, 2.0]
    assert throttle.search_failures == 0


@pytest.mark.parametrize(
    ("workflow_deadline", "retry_after"),
    [(None, 3600), (1050, 65)],
    ids=["deep-deadline", "earlier-workflow-deadline"],
)
def test_deep_cooldown_past_deadline_skips_requests_and_film_updates(
    tmp_path, monkeypatch, workflow_deadline, retry_after,
):
    clock = [1000.0]
    requests_started = []
    waits = []
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])

    def sleep(seconds):
        waits.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", sleep)

    class LimitedSession:
        def get(self, url, *, timeout):
            requests_started.append((clock[0], timeout))
            response = requests.Response()
            response.url = url
            response.status_code = 429
            response.headers["Retry-After"] = str(retry_after)
            return response

    provider = SdilejProvider(
        LimitedSession(), None,
        discovery_timeout_seconds=900, prepare_deadline_monotonic=workflow_deadline,
    )
    pipeline = SyncPipeline(
        source_provider=provider, source_session=provider.session, target_session=None,
        state=StateStore(tmp_path / "scan.json"),
        selected_sources=SelectedSourceStore(tmp_path / "manifest.jsonl"),
        subtitle_queue=SubtitleQueue(tmp_path / "subtitles.jsonl"),
    )
    films = [Film(1, "first", "Film", None, 2000, 100, "en")]
    pipeline.state.record_attempt(1, {
        "status": "source_deep_scan_needed", "selection_policy": discovery_policy(films[0]),
    })
    original_state = pipeline.state.snapshot(1)

    # Both the worker that receives 429 and its next pass yield without
    # touching the queue. In particular no request starts at 4600.
    for _ in range(2):
        assert pipeline.prepare_sources(films, 1, deep_scan_only=True) == []
        assert pipeline.state.snapshot(1) == original_state
    assert provider.discovery_throttle.rate_limit_until == 1000 + retry_after
    assert requests_started == [(1000, 45)]
    assert waits == []


def test_deep_checks_deadline_again_after_waiting_for_request_gap(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])

    def oversleep(_seconds):
        clock[0] = 1004

    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", oversleep)
    session = FakeSession()
    provider = SdilejProvider(session, None, discovery_timeout_seconds=3)
    provider.discovery_throttle.last_request = clock[0]
    with pytest.raises(SdilejError, match="deadline expired before source request"):
        provider.discover(Film(1, "film", "Film", None, None, 100, "en"))
    assert session.seen_urls == []
    assert provider.discovery_throttle.last_request == 1000


@pytest.mark.parametrize("fast_lane,probe_timeout,request_timeouts", [
    (True, 20, [15, 15]),
    (False, 20, [45, 40, 30]),
])
def test_discovery_budget_is_shared_by_requests_and_media_probe(
    monkeypatch, fast_lane, probe_timeout, request_timeouts,
):
    clock = [100.0]
    timeouts = []
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])

    class Session(FakeSession):
        def get(self, url, *, timeout):
            timeouts.append(timeout)
            clock[0] += 10
            return super().get(url)

    def slow_probe(_command, *, timeout, **_kwargs):
        assert timeout == probe_timeout
        clock[0] += timeout
        raise subprocess.TimeoutExpired("ffprobe", timeout)

    with monkeypatch.context() as context:
        context.setattr("sdilej_to_prehrajto.sdilej.subprocess.run", slow_probe)
        provider = SdilejProvider(
            Session(), None, fast_lane=fast_lane,
            max_candidates=3 if fast_lane else None,
            discovery_timeout_seconds=40 if fast_lane else 50, request_gap_seconds=0,
        )
        error_type = DeepScanRequired if fast_lane else SdilejError
        with pytest.raises(error_type, match="budget exhausted|deadline expired"):
            provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))

    assert timeouts == request_timeouts


@pytest.mark.parametrize("rejected_first", [False, True])
def test_fast_lane_returns_first_verified_source_before_other_queries(rejected_first):
    session = FakeSession()
    sampled = []

    class Detector:
        def detect(self, url, *, deadline):
            assert deadline > 0
            sampled.append(url)
            return "en", 0.95

    def probe(url):
        if rejected_first and "id=10" in url:
            return {"duration_sec": 1000}
        return {}

    provider = SdilejProvider(session, Detector(), media_probe=probe, fast_lane=True,
                              max_candidates=3, request_gap_seconds=0)
    film = Film(1, "film", "Film", "Another Title", 2000, 100, "en")
    expected = "20" if rejected_first else "10"

    assert [candidate.source_id for candidate in provider.discover(film)] == [expected]
    assert sum("/s/" in url for url in session.seen_urls) == 1
    assert len(sampled) == 1
    assert f"id={expected}" in sampled[0]


@pytest.mark.parametrize("phase", ["search", "sample"])
def test_fast_lane_hands_off_first_candidate_problem(monkeypatch, phase):
    session = FakeSession()
    sampled = []

    class Detector:
        def detect(self, url, *, deadline):
            sampled.append(url)
            raise LanguageDetectionError("temporary failure")

    provider = SdilejProvider(session, Detector(), media_probe=lambda _url: {},
                              fast_lane=True, max_candidates=3, request_gap_seconds=0)
    if phase == "search":
        def fail_search(query):
            session.seen_urls.append(query)
            raise SdilejError("temporary failure")

        monkeypatch.setattr(provider, "search_by_quality", fail_search)

    film = Film(1, "film", "Film", "Another Title", 2000, 100, "en")
    with pytest.raises(DeepScanRequired, match="needs deep review"):
        provider.discover(film)

    assert len(session.seen_urls) == (1 if phase == "search" else 2)
    assert len(sampled) == (0 if phase == "search" else 1)


def test_deep_lane_passes_deadline_to_whisper_and_consensus(monkeypatch):
    detector = WhisperLanguageDetector(deep_review=True)
    stages = []

    def detect(_url, *, deadline):
        stages.append(("initial", deadline))
        return "cs", 0.4

    def consensus(_url, _duration, *, deadline, **_options):
        stages.append(("consensus", deadline))
        return "cs", 0.95

    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: 100)
    monkeypatch.setattr(detector, "detect", detect)
    monkeypatch.setattr(detector, "detect_consensus", consensus)
    provider = SdilejProvider(FakeSession(), detector, media_probe=lambda _url: {},
                              request_gap_seconds=0, discovery_timeout_seconds=30)

    assert len(provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))) == 1
    assert stages == [("initial", 130), ("consensus", 130)]


@pytest.mark.parametrize("source_count", [1, 2])
def test_catalog_selection_queues_single_or_equal_resolution_sources(
    tmp_path, monkeypatch, source_count,
):
    class CatalogSession(FakeSession):
        def get(self, url, **_kwargs):
            self.seen_urls.append(url)
            return FakeResponse(
                '<h1>Film (2000).mkv</h1><p>Délka 01:40:00 640x480</p>'
                '<a href="https://data.sdilej.cz/sdilej_profi.php?id=10">Stáhnout rychle</a>'
            )

    session = CatalogSession()
    provider = SdilejProvider(session, None, fast_lane=source_count == 1, catalog_selection=True,
                              request_gap_seconds=0)
    film = Film(1, "film", "Film", "Another Title", 2000, 100, "en")
    candidates = [
        Candidate(source_id, f"https://sdilej.cz/{source_id}/film.mkv",
                  "Film (2000).mkv", 100_000_000, 6000, 640, 480)
        for source_id in ("10", "20")[:source_count]
    ]
    other_film = Candidate(
        "30", "https://sdilej.cz/30/other.mkv", "Another Film (2001).mkv",
        8_000_000_000, 6000, 3840, 2160,
    )
    queries = []

    def search(query):
        queries.append(query)
        return [other_film, *candidates]

    def verify(*_args):
        pytest.fail("A direct catalog selection must not probe media or sample audio")

    monkeypatch.setattr(provider, "search_by_quality", search)
    monkeypatch.setattr(provider, "_verify_candidate", verify)
    manifest_path = tmp_path / "manifest.jsonl"
    pipeline = SyncPipeline(
        source_provider=provider, source_session=session, target_session=None,
        state=StateStore(tmp_path / "state.json"),
        selected_sources=SelectedSourceStore(manifest_path),
        subtitle_queue=SubtitleQueue(tmp_path / "subtitles.jsonl"),
    )
    pipeline.state.record_attempt(1, {
        "status": "no_acceptable_source",
        "selection_policy": SELECTION_POLICY,
        "discovery_complete": True,
        "empty_reason": "media_rejected",
    })

    assert len(pipeline.prepare_sources([film], 1)) == 1
    assert queries == ["Film"]
    assert session.seen_urls == [candidates[0].url]
    pipeline.selected_sources = SelectedSourceStore(manifest_path)
    row = pipeline.build_plan([film], 1, verified_only=True)[0]
    assert row["selected"]["catalog_selected"] is True
    assert row["selected"]["language_tier"] == "unknown"
    assert row["display_name"] == "Film (2000) SD"
    assert row["needs_czech_subtitles"] is False


@pytest.mark.parametrize("empty", [True, False])
def test_fast_catalog_worker_performs_one_search_before_handoff(monkeypatch, empty):
    session = FakeSession()
    provider = SdilejProvider(session, None, catalog_selection=True, fast_lane=True,
                              request_gap_seconds=0)
    if empty:
        def search(url, **_kwargs):
            session.seen_urls.append(url)
            return FakeResponse("Na tvůj dotaz jsme nic nenašli")

        monkeypatch.setattr(session, "get", search)
    film = Film(1, "film", "Film", "Another Title", 2000, 100, "en")
    with pytest.raises(DeepScanRequired, match="needs source selection or another title"):
        provider.discover(film)
    assert session.seen_urls == ["https://sdilej.cz/film/s/-6"]


def test_catalog_selection_uses_highest_resolution_without_probing(monkeypatch):
    provider = SdilejProvider(FakeSession(), None, catalog_selection=True,
                              request_gap_seconds=0)
    film = Film(1, "film", "Film", None, 2000, 100, "en")
    search = provider.search_by_quality
    monkeypatch.setattr(provider, "search_by_quality", lambda query: search(query)[::-1])
    monkeypatch.setattr(provider, "_verify_candidate", lambda *_: pytest.fail("Unexpected probe"))

    selected = rank_candidates(provider.discover(film))[0]

    assert selected.source_id == "10"
    assert selected.catalog_selected is True


def test_fast_uncertain_audio_hands_off_without_publishing(tmp_path):
    class Detector:
        def detect(self, _url, *, deadline):
            assert deadline is not None
            return "cs", 0.4

        def detect_consensus(self, *_args, **_kwargs):
            pytest.fail("The fast worker must leave audio consensus to a deep worker")

    provider = SdilejProvider(
        FakeSession(), Detector(), media_probe=lambda _url: {},
        fast_lane=True, max_candidates=3, request_gap_seconds=0,
    )
    pipeline = SyncPipeline(
        source_provider=provider, source_session=provider.session, target_session=None,
        state=StateStore(tmp_path / "scan.json"),
        selected_sources=SelectedSourceStore(tmp_path / "manifest.jsonl"),
        subtitle_queue=SubtitleQueue(tmp_path / "subtitles.jsonl"),
    )
    film = Film(1, "film", "Film", None, 2000, 100, "en")
    assert pipeline.prepare_sources([film], 1) == []
    assert not pipeline.selected_sources.get(1)
    assert pipeline.state.snapshot(1)["attempts"][-1]["status"] == "source_deep_scan_needed"
    visited = len(provider.session.seen_urls)
    assert pipeline.prepare_sources([film], 1) == []
    assert len(provider.session.seen_urls) == visited


def test_fast_manifest_is_consumable_before_slow_network_request_finishes(tmp_path):
    def git(*args):
        return subprocess.check_output(["git", *map(str, args)], stderr=subprocess.PIPE)

    remote = tmp_path / "origin.git"
    producer = tmp_path / "producer"
    uploader = tmp_path / "uploader"
    git("init", "--bare", "--initial-branch=main", remote)
    git("clone", remote, producer)
    git("-C", producer, "config", "user.name", "Test Uploader")
    git("-C", producer, "config", "user.email", "uploader@example.test")
    git("-C", producer, "commit", "--allow-empty", "-m", "Initialize production state")
    git("-C", producer, "push", "origin", "main")
    git("clone", remote, uploader)

    entered = Event()
    release = Event()

    class SlowSession(FakeSession):
        def get(self, *_args, **_kwargs):
            entered.set()
            assert release.wait(10)
            raise requests.Timeout

    class BoundedDetector(FakeDetector):
        def detect(self, url, *, deadline=None):
            assert deadline is not None
            return super().detect(url)

    def checkpointed_pipeline(workspace, provider, *, producer_lane=False):
        manifest = workspace / "manifests/selected-sources.jsonl"
        state_path = workspace / ("state/source-scan.json" if producer_lane else "state/sync.json")
        persister = GitStatePersister(workspace, (manifest,)) if producer_lane else None
        return SyncPipeline(
            source_provider=provider, source_session=provider.session, target_session=None,
            state=StateStore(state_path, on_persist=persister),
            selected_sources=SelectedSourceStore(manifest),
            subtitle_queue=SubtitleQueue(workspace / "plans/subtitle-followup.jsonl"),
        )

    throttle = DiscoveryThrottle()
    fast_provider = SdilejProvider(
        FakeSession(), BoundedDetector(), discovery_throttle=throttle,
        fast_lane=True, max_candidates=3, discovery_timeout_seconds=90,
        request_gap_seconds=0, media_probe=lambda _url: {},
    )
    slow_provider = SdilejProvider(
        SlowSession(), None, discovery_throttle=throttle, request_gap_seconds=0,
    )
    fast = checkpointed_pipeline(producer, fast_provider, producer_lane=True)
    slow = checkpointed_pipeline(producer, slow_provider, producer_lane=True)
    slow.state = fast.state
    slow.selected_sources = fast.selected_sources
    difficult = Film(1, "slow", "Slow Film", None, 2000, 100, "en")
    easy = Film(2, "film", "Film", None, 2000, 100, "en")
    fast.state.record_attempt(1, {
        "status": "source_deep_scan_needed", "selection_policy": discovery_policy(difficult),
    })
    with ThreadPoolExecutor(max_workers=2) as executor:
        slow_result = executor.submit(slow.prepare_sources, [difficult], 1, deep_scan_only=True)
        try:
            assert entered.wait(3)
            fast_result = executor.submit(fast.prepare_sources, [difficult, easy], 1)
            assert fast_result.result(timeout=3)[0]["selected"]["source_id"] == "10"
            assert not slow_result.done()

            # Use the same remote manifest read and planner as the real uploader.
            upload_pipeline = checkpointed_pipeline(uploader, fast_provider)
            manifest = GitStatePersister(uploader).read_remote_file("manifests/selected-sources.jsonl")
            upload_pipeline.selected_sources.merge_jsonl(manifest)
            assert upload_pipeline.build_plan([difficult, easy], 2, verified_only=True)[0][
                "film"
            ]["cr_film_id"] == 2
            rows = [json.loads(line) for line in manifest.splitlines()]
            assert [(row["cr_film_id"], row["selection_policy"]) for row in rows] == [
                (2, SELECTION_POLICY)
            ]
            assert "sample_url" not in rows[0] and "download_url" not in rows[0]
            assert not slow_result.done()
        finally:
            release.set()
        assert slow_result.result(timeout=3) == []

    fast.state.persist_external("flush")
    restarted = tmp_path / "restarted"
    git("clone", remote, restarted)
    resumed = checkpointed_pipeline(restarted, fast_provider, producer_lane=True)
    visited = len(fast_provider.session.seen_urls)
    assert resumed.prepare_sources([difficult, easy], 2) == []
    assert resumed.prepare_sources([difficult, easy], 2, deep_scan_only=True) == []
    assert len(fast_provider.session.seen_urls) == visited
    assert not resumed.selected_sources.get(1)
    assert resumed.selected_sources.get(2)["source_id"] == "10"
    assert resumed.state.snapshot(1)["attempts"][-1]["status"] == "source_deep_scan_failed"


@pytest.mark.parametrize('strongest', [.730, .640])
def test_unanimous_language_sections_still_require_a_qualified_audio_sample(monkeypatch, strongest):
    detector = WhisperLanguageDetector()
    samples = iter([('es', .473), ('es', strongest), ('es', .456), ('es', .501)])
    monkeypatch.setattr(detector, '_detect_at', lambda *_args: next(samples))
    provider = SdilejProvider(FakeSession(), detector, request_gap_seconds=0,
                              media_probe=lambda _url: {})
    film = Film(1, 'film', 'Film', None, 2000, 100, 'en')
    candidate = Candidate('20', 'https://sdilej.cz/20/film.mkv', 'Film (2000)', size_bytes=2_000_000_000)
    if strongest < .65:
        with pytest.raises(LanguageDetectionError, match='confidence is too low'):
            provider._verify_candidate(film, candidate)
    else:
        result = provider._verify_candidate(film, candidate)
        assert result.audio_language == 'es'
        assert result.language_probability == strongest
        assert result.language_tier == LanguageTier.FOREIGN_AUDIO


@pytest.mark.parametrize('original_confidence', [.99, .2])
def test_broken_player_samples_original_and_retains_confidence_floor(original_confidence):
    seen = []

    class Detector:
        def detect(self, url):
            seen.append(url)
            if 'stream2.' in url:
                raise AudioSampleError('ffmpeg could not create an audio sample')
            return 'cs', original_confidence

    provider = SdilejProvider(FakeSession(), Detector(), request_gap_seconds=0,
                              media_probe=lambda _url: {})
    film = Film(1, 'film', 'Film', None, 2000, 100, 'en')
    candidate = Candidate('20', 'https://sdilej.cz/20/film.mkv', 'Film (2000)', size_bytes=2_000_000_000)
    if original_confidence < .65:
        with pytest.raises(LanguageDetectionError, match='confidence is too low'):
            provider._verify_candidate(film, candidate)
    else:
        result = provider._verify_candidate(film, candidate)
        assert result.language_tier == LanguageTier.CZECH_AUDIO
        assert result.sample_url == result.download_url
    assert seen == ['https://stream2.sdilej.cz/sdilej_profi.php?id=20&stream=1',
                    'https://data.sdilej.cz/sdilej_profi.php?id=20']


def test_inference_failure_does_not_retry_another_media_endpoint():
    seen = []

    class Detector:
        def detect(self, url):
            seen.append(url)
            raise LanguageDetectionError('Whisper inference timed out')

    provider = SdilejProvider(FakeSession(), Detector(), request_gap_seconds=0,
                              media_probe=lambda _url: {})
    with pytest.raises(LanguageDetectionError, match='inference timed out'):
        provider._verify_candidate(Film(1, 'film', 'Film', None, 2000, 100, 'en'),
                                   Candidate('20', 'https://sdilej.cz/20/film.mkv', 'Film (2000)', size_bytes=2_000_000_000))
    assert len(seen) == 1


@pytest.mark.parametrize('fallback', [True, False])
@pytest.mark.parametrize('during_retry', [True, False])
@pytest.mark.parametrize('first_verified', [True, False])
def test_verification_deadline_retains_only_verified_deep_fallbacks(monkeypatch, fallback, during_retry, first_verified):
    clock = [0.0]
    monkeypatch.setattr('sdilej_to_prehrajto.sdilej.time.monotonic', lambda: clock[0])
    provider = SdilejProvider(FakeSession(), FakeDetector(), request_gap_seconds=0,
                              media_probe=lambda _url: {}, discovery_timeout_seconds=10,
                              allow_unresolved_fallback=fallback)
    verify = provider._verify_candidate
    inspected = []

    def verify_with_deadline(film, candidate):
        inspected.append(candidate.source_id)
        if len(inspected) == 1:
            result = verify(film, candidate) if first_verified else None
            if not during_retry:
                clock[0] = 11
            return result
        clock[0] = 11
        raise LanguageDetectionError('Temporary sample failure')

    monkeypatch.setattr(provider, '_verify_candidate', verify_with_deadline)
    film = Film(1, 'film', 'Film', None, 2000, 100, 'en')
    if fallback and first_verified:
        discovered = provider.discover(film)
        assert [candidate.source_id for candidate in discovered] == ['10']
        assert rank_candidates(discovered) == discovered
    else:
        with pytest.raises(SdilejError, match='deadline expired'):
            provider.discover(film)
    assert inspected == (['10', '20'] if during_retry else ['10'])


def test_fast_scan_deadline_still_requires_deep_scan_with_verified_candidate(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr('sdilej_to_prehrajto.sdilej.time.monotonic', lambda: clock[0])
    provider = SdilejProvider(FakeSession(), FakeDetector(), request_gap_seconds=0,
                              media_probe=lambda _url: {}, discovery_timeout_seconds=10,
                              max_candidates=2, allow_unresolved_fallback=True)
    verify = provider._verify_candidate

    def verify_with_deadline(film, candidate):
        result = verify(film, candidate)
        clock[0] = 11
        return result

    monkeypatch.setattr(provider, '_verify_candidate', verify_with_deadline)
    with pytest.raises(DeepScanRequired, match='deadline expired'):
        provider.discover(Film(1, 'film', 'Film', None, 2000, 100, 'en'))


def test_discovery_does_not_drop_lower_quality_czech_audio() -> None:
    detector = FakeDetector()
    provider = SdilejProvider(
        FakeSession(), detector, request_gap_seconds=0, media_probe=lambda _url: {}
    )
    film = Film(1, "film", "Film", None, 2000, 100, "en")
    discovered = provider.discover(film)
    assert rank_candidates(discovered)[0].language_tier == LanguageTier.CZECH_AUDIO
    assert len(detector.seen) == 2


@pytest.mark.parametrize("original", ["葉問", "ஜெய் பீம்"])
def test_unsearchable_alternative_title_preserves_verified_candidates(original):
    session = FakeSession()
    provider = SdilejProvider(session, FakeDetector(), request_gap_seconds=0,
                              media_probe=lambda _url: {})
    discovered = provider.discover(Film(1, "film", "Film", original, 2000, 100, "en"))
    assert rank_candidates(discovered)[0].language_tier == LanguageTier.CZECH_AUDIO
    assert [url for url in session.seen_urls if "/s/" in url] == [
        "https://sdilej.cz/film-2000/s/-6", "https://sdilej.cz/film/s/-6",
    ]


def test_no_searchable_title_is_not_treated_as_valid_empty_search():
    session = FakeSession()
    provider = SdilejProvider(session, FakeDetector(), request_gap_seconds=0)
    with pytest.raises(SdilejError, match="No searchable title"):
        provider.discover(Film(1, "film", "葉問", None, 2008, 100, "zh"))
    assert session.seen_urls == []


def test_discovery_stops_at_4k_when_czech_audio_is_verified() -> None:
    class AlwaysCzechDetector(FakeDetector):
        def detect(self, url: str) -> tuple[str, float]:
            self.seen.append(url)
            return "cs", 0.99

    detector = AlwaysCzechDetector()
    provider = SdilejProvider(
        FakeSession(), detector, request_gap_seconds=0, media_probe=lambda _url: {}
    )
    film = Film(1, "film", "Film", None, 2000, 100, "en")

    discovered = provider.discover(film)

    assert len(discovered) == 1
    assert (discovered[0].width, discovered[0].height) == (3840, 2160)
    assert discovered[0].language_tier == LanguageTier.CZECH_AUDIO
    assert len(detector.seen) == 1


def test_search_uses_exact_sdilej_quality_filter_urls() -> None:
    session = FakeSession()
    provider = SdilejProvider(
        session,
        FakeDetector(),
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    provider.search("Film 2000", "4k")
    provider.search("Film 2000", "1080")
    provider.search_by_quality("Film 2000")

    assert session.seen_urls == [
        "https://sdilej.cz/film-2000/s/--4k",
        "https://sdilej.cz/film-2000/s/--1080",
        "https://sdilej.cz/film-2000/s/-6",
    ]


def test_discovery_deadline_defers_film_without_searching() -> None:
    session = FakeSession()
    provider = SdilejProvider(
        session,
        FakeDetector(),
        discovery_timeout_seconds=0,
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    with pytest.raises(SdilejError, match="deadline"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))
    assert session.seen_urls == []


def test_discovery_deadline_during_verification_is_retryable(monkeypatch) -> None:
    provider = SdilejProvider(
        FakeSession(),
        FakeDetector(),
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )
    expired = False

    def fail_verification(_film, _candidate):
        nonlocal expired
        expired = True
        raise LanguageDetectionError("temporary sample failure")

    monkeypatch.setattr(provider, "_verify_candidate", fail_verification)
    monkeypatch.setattr(
        "sdilej_to_prehrajto.sdilej.time.monotonic",
        lambda: 301.0 if expired else 0.0,
    )

    with pytest.raises(SdilejError, match="verification completed"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))


def test_audio_hint_distinguishes_dubbing_from_subtitles() -> None:
    assert audio_language_hint("Schindleruv seznam 4K CZ.mkv") == "cs"
    assert audio_language_hint("Schindleruv seznam CZ dubbing.mkv") == "cs"
    assert audio_language_hint("Schindleruv seznam CZ titulky.mkv") is None


class ConflictDetector:
    def detect(self, _url: str) -> tuple[str, float]:
        return "pl", 0.68

    def detect_consensus(self, _url, _duration, **kwargs) -> tuple[str, float]:
        assert kwargs["preferred_language"] == "cs"
        return "cs", 0.88


def test_discovery_resamples_explicit_czech_source_on_whisper_conflict() -> None:
    class CzechNamedSession(FakeSession):
        def get(self, url: str, **kwargs) -> FakeResponse:
            response = super().get(url, **kwargs)
            if "/s/" not in url:
                response.text = response.text.replace(
                    "Film (2000).mkv", "Film (2000) CZ dubbing.mkv"
                )
            return response

    provider = SdilejProvider(
        CzechNamedSession(),
        ConflictDetector(),
        max_candidates=1,
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )
    film = Film(1, "film", "Film", None, 2000, 100, "en")
    discovered = provider.discover(film)
    assert discovered[0].language_tier == LanguageTier.CZECH_AUDIO
    assert discovered[0].language_evidence == "whisper_multisample_filename_conflict"


@pytest.mark.parametrize('confidence', [0.96, 0.45])
def test_low_confidence_intro_resamples_without_filename_hint(confidence):
    class Detector:
        def detect(self, _url):
            return 'en', 0.33

        def detect_consensus(self, _url, duration, **kwargs):
            assert duration == 6000
            assert kwargs == {'initial': ('en', 0.33), 'preferred_language': None}
            return 'cs', confidence

    provider = SdilejProvider(FakeSession(), Detector(), request_gap_seconds=0,
                              media_probe=lambda _url: {})
    film = Film(1, 'film', 'Film', None, 2000, 100, 'en')
    candidate = Candidate('20', 'https://sdilej.cz/20/film.mkv', 'Film (2000)', size_bytes=2_000_000_000)
    if confidence < .65:
        with pytest.raises(LanguageDetectionError, match='confidence is too low'):
            provider._verify_candidate(film, candidate)
    else:
        detail = provider._verify_candidate(film, candidate)
        assert detail.language_tier == LanguageTier.CZECH_AUDIO
        assert detail.language_evidence == 'whisper_multisample_low_confidence'
        assert detail.language_probability == confidence


def test_confident_language_without_filename_conflict_is_not_resampled():
    class Detector:
        def detect(self, _url):
            return 'en', .99

        def detect_consensus(self, *_args, **_kwargs):
            pytest.fail('Confident speech does not require extra media reads')

    provider = SdilejProvider(FakeSession(), Detector(), request_gap_seconds=0,
                              media_probe=lambda _url: {})
    detail = provider._verify_candidate(Film(1, 'film', 'Film', None, 2000, 100, 'en'),
                                        Candidate('20', 'https://sdilej.cz/20/film.mkv', 'Film (2000)', size_bytes=2_000_000_000))
    assert detail.language_evidence == 'whisper_remote_sample'


def test_discovery_uses_probed_original_media_metadata() -> None:
    seen_urls: list[str | None] = []

    def probe(url: str | None) -> dict[str, object]:
        seen_urls.append(url)
        return {
            "video_codec": "h265",
            "width": 3840,
            "height": 1600,
            "duration_sec": 6997,
        }

    provider = SdilejProvider(
        FakeSession(),
        type(
            "AlwaysCzechDetector",
            (),
            {"detect": lambda self, _url: ("cs", 0.99)},
        )(),
        max_candidates=1,
        request_gap_seconds=0,
        media_probe=probe,
    )
    discovered = provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))

    assert len(discovered) == 1
    assert seen_urls == ["https://data.sdilej.cz/sdilej_profi.php?id=10"]
    assert discovered[0].video_codec == "h265"
    assert (discovered[0].width, discovered[0].height) == (3840, 1600)
    assert discovered[0].duration_sec == 6997


@pytest.mark.parametrize("original_duration,expected_count", [(8249, 1), (7200, 0)])
def test_discovery_checks_original_runtime_when_search_duration_is_short(
    monkeypatch, original_duration, expected_count,
) -> None:
    provider = SdilejProvider(
        FakeSession(), FakeDetector(), request_gap_seconds=0,
        media_probe=lambda _url: {"duration_sec": original_duration},
    )
    candidate = Candidate(
        "10", "https://sdilej.cz/10/film.mkv", "Film (2000) 4K CZ.mkv",
        size_bytes=6_000_000_000, duration_sec=7200, width=3840, height=1600,
    )
    monkeypatch.setattr(provider, "search_by_quality", lambda _query: [candidate])

    discovered = provider.discover(Film(1, "film", "Film", None, 2000, 139, "en"))

    assert len(discovered) == expected_count
    if discovered:
        assert discovered[0].duration_sec == original_duration


@pytest.mark.parametrize("deep", [False, True])
def test_unavailable_probe_cannot_rule_out_short_reported_runtime(monkeypatch, deep):
    provider = SdilejProvider(
        FakeSession(), FakeDetector(), request_gap_seconds=0,
        max_candidates=None if deep else 3, allow_unresolved_fallback=deep,
        media_probe=lambda _url: {},
    )
    candidate = Candidate(
        "10", "https://sdilej.cz/10/film.mkv", "Film (2000) 4K CZ.mkv",
        size_bytes=6_000_000_000, duration_sec=7200, width=3840, height=1600,
    )
    monkeypatch.setattr(provider, "search_by_quality", lambda _query: [candidate])

    with pytest.raises(SdilejError if deep else DeepScanRequired):
        provider.discover(Film(1, "film", "Film", None, 2000, 139, "en"))
    assert provider.empty_reason is None


def test_discovery_searches_title_with_and_without_year() -> None:
    class YearlessResultSession:
        def __init__(self) -> None:
            self.seen_urls: list[str] = []

        def get(self, url: str, **_kwargs) -> FakeResponse:
            self.seen_urls.append(url)
            if "/film-2000/s/" in url:
                return FakeResponse("Na tvůj dotaz jsme nic nenašli.")
            if "/film/s/-6" in url:
                return FakeResponse(
                    '<div class="videobox"><a href="/10/film-4k-cz.mkv" '
                    'title="Film 4K CZ"></a>'
                    '<p>6GB / Délka 01:40:00 / 4K</p></div>'
                )
            return FakeResponse(
                '<h1>Film 4K CZ.mkv</h1><div>Délka 01:40:00</div>'
                '<div>3840x1600</div>'
                '<a href="https://data.sdilej.cz/sdilej_profi.php?id=10">Stáhnout rychle</a>'
                '<script>https://stream2.sdilej.cz/sdilej_profi.php?id=10&amp;stream=1</script>'
            )

    class AlwaysCzechDetector:
        def detect(self, _url: str) -> tuple[str, float]:
            return "cs", 0.99

    session = YearlessResultSession()
    provider = SdilejProvider(
        session,
        AlwaysCzechDetector(),
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    discovered = provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))

    assert discovered[0].source_id == "10"
    assert "https://sdilej.cz/film-2000/s/-6" in session.seen_urls
    assert "https://sdilej.cz/film/s/-6" in session.seen_urls


def test_discovery_does_not_fall_back_when_4k_verification_is_transient() -> None:
    class QualityAwareSession:
        def get(self, url: str, **_kwargs) -> FakeResponse:
            if "/s/-6" in url:
                return FakeResponse(
                    '<div class="videobox"><a href="/10/film-4k.mkv" '
                    'title="Film (2000) 4K CZ"></a>'
                    '<p>6GB / Délka 01:40:00 / 4K</p></div>'
                    '<div class="videobox"><a href="/20/film-1080.mkv" '
                    'title="Film (2000) 1080p CZ"></a>'
                    '<p>4GB / Délka 01:40:00 / 1080p</p></div>'
                )
            if "/10/" in url:
                raise LanguageDetectionError("temporary 4K sampling failure")
            return FakeResponse(
                '<h1>Film (2000) 1080p CZ.mkv</h1><div>Délka 01:40:00</div>'
                '<div>1920x1080</div>'
                '<a href="https://data.sdilej.cz/sdilej_profi.php?id=20">Stáhnout rychle</a>'
                '<script>https://stream2.sdilej.cz/sdilej_profi.php?id=20&amp;stream=1</script>'
            )

    provider = SdilejProvider(
        QualityAwareSession(),
        FakeDetector(),
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    with pytest.raises(SdilejError, match="could not be fully verified"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))


def test_deep_discovery_uses_verified_fallback_after_4k_failure() -> None:
    class QualityAwareSession:
        def get(self, url: str, **_kwargs) -> FakeResponse:
            if "/s/-6" in url:
                return FakeResponse(
                    '<div class="videobox"><a href="/10/film-4k.mkv" '
                    'title="Film (2000) 4K CZ"></a>'
                    '<p>6GB / Délka 01:40:00 / 4K</p></div>'
                    '<div class="videobox"><a href="/20/film-1080.mkv" '
                    'title="Film (2000) 1080p CZ"></a>'
                    '<p>4GB / Délka 01:40:00 / 1080p</p></div>'
                )
            if "/10/" in url:
                raise LanguageDetectionError("unavailable 4K source")
            return FakeResponse(
                '<h1>Film (2000) 1080p CZ.mkv</h1><div>Délka 01:40:00</div>'
                '<div>1920x1080</div>'
                '<a href="https://data.sdilej.cz/sdilej_profi.php?id=20">Stáhnout rychle</a>'
                '<script>https://stream2.sdilej.cz/sdilej_profi.php?id=20&amp;stream=1</script>'
            )

    provider = SdilejProvider(
        QualityAwareSession(),
        FakeDetector(),
        allow_unresolved_fallback=True,
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    discovered = provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))

    assert [candidate.source_id for candidate in discovered] == ["20"]


def test_discovery_does_not_choose_larger_same_tier_after_smaller_failure() -> None:
    class SameTierSession:
        def get(self, url: str, **_kwargs) -> FakeResponse:
            if "/s/-6" in url:
                return FakeResponse(
                    '<div class="videobox"><a href="/10/small-4k.mkv" '
                    'title="Film (2000) 4K CZ"></a>'
                    '<p>6GB / Délka 01:40:00 / 4K</p></div>'
                    '<div class="videobox"><a href="/20/large-4k.mkv" '
                    'title="Film (2000) 4K CZ"></a>'
                    '<p>12GB / Délka 01:40:00 / 4K</p></div>'
                )
            if "/10/" in url:
                raise LanguageDetectionError("temporary smaller-source failure")
            return FakeResponse(
                '<h1>Film (2000) 4K CZ.mkv</h1><div>Délka 01:40:00</div>'
                '<div>3840x1600</div>'
                '<a href="https://data.sdilej.cz/sdilej_profi.php?id=20">Stáhnout rychle</a>'
                '<script>https://stream2.sdilej.cz/sdilej_profi.php?id=20&amp;stream=1</script>'
            )

    class AlwaysCzechDetector:
        def detect(self, _url: str) -> tuple[str, float]:
            return "cs", 0.99

    provider = SdilejProvider(
        SameTierSession(),
        AlwaysCzechDetector(),
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    with pytest.raises(SdilejError, match="could not be fully verified"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))


def test_fast_discovery_delegates_after_candidate_budget() -> None:
    provider = SdilejProvider(
        FakeSession(),
        FakeDetector(),
        max_candidates=1,
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    with pytest.raises(DeepScanRequired, match="Candidate limit"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))


def test_discovery_ignores_mislabeled_4k_until_real_4k_is_verified() -> None:
    class MislabeledQualitySession:
        def get(self, url: str, **_kwargs) -> FakeResponse:
            if "/s/-6" in url:
                return FakeResponse(
                    '<div class="videobox"><a href="/10/small-fake-4k.mkv" '
                    'title="Film (2000) 4K CZ"></a>'
                    '<p>3GB / Délka 01:40:00 / 4K</p></div>'
                    '<div class="videobox"><a href="/20/real-4k.mkv" '
                    'title="Film (2000) 4K CZ"></a>'
                    '<p>6GB / Délka 01:40:00 / 4K</p></div>'
                )
            if "/s/" in url:
                return FakeResponse("")
            source_id = url.split("/")[3]
            dimensions = "1920x1080" if source_id == "10" else "3840x1600"
            return FakeResponse(
                f'<h1>Film (2000) CZ.mkv</h1><div>Délka 01:40:00</div>'
                f'<div>{dimensions}</div>'
                f'<a href="https://data.sdilej.cz/sdilej_profi.php?id={source_id}">Stáhnout rychle</a>'
                f'<script>https://stream2.sdilej.cz/sdilej_profi.php?id={source_id}&amp;stream=1</script>'
            )

    class AlwaysCzechDetector:
        def detect(self, _url: str) -> tuple[str, float]:
            return "cs", 0.99

    provider = SdilejProvider(
        MislabeledQualitySession(),
        AlwaysCzechDetector(),
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    discovered = provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))

    assert rank_candidates(discovered)[0].source_id == "20"
    assert (rank_candidates(discovered)[0].width, rank_candidates(discovered)[0].height) == (
        3840,
        1600,
    )


def test_discovery_retries_transient_language_failure_for_best_source() -> None:
    class FlakyDetector:
        def __init__(self) -> None:
            self.calls = 0

        def detect(self, _url: str) -> tuple[str, float]:
            self.calls += 1
            if self.calls == 1:
                raise LanguageDetectionError("temporary sample failure")
            return "cs", 0.99

    detector = FlakyDetector()
    provider = SdilejProvider(
        FakeSession(),
        detector,
        request_gap_seconds=0,
        media_probe=lambda _url: {},
    )

    discovered = provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))

    assert detector.calls == 2
    assert len(discovered) == 1
    assert (discovered[0].width, discovered[0].height) == (3840, 2160)


def test_catalog_alias_survives_round_trip_and_verifies_detail():
    film = Film.from_dict({"cr_film_id": 1, "title": "葉問", "year": 2000,
                           "runtime_min": 100, "search_titles": ["葉問", "Film"]})
    session = FakeSession()
    provider = SdilejProvider(session, FakeDetector(), request_gap_seconds=0, media_probe=lambda url: {})
    assert Film.from_dict(film.to_dict()) == film
    assert rank_candidates(provider.discover(film))[0].source_id == "20"
    assert len([u for u in session.seen_urls if "/s/" in u]) == 2


def test_inconclusive_audio_does_not_repeat_the_same_samples(monkeypatch):
    from sdilej_to_prehrajto.sdilej import LowLanguageConfidence
    seen = []
    def uncertain(film, candidate):
        seen.append(candidate.source_id)
        raise LowLanguageConfidence("Whisper language confidence is too low")
    provider = SdilejProvider(FakeSession(), None, allow_unresolved_fallback=True, request_gap_seconds=0)
    monkeypatch.setattr(provider, "_verify_candidate", uncertain)
    with pytest.raises(SdilejError, match="Audio language remains uncertain"):
        provider.discover(Film(1, "film", "Film", None, 2000, 100, "en"))
    assert seen and len(seen) == len(set(seen))


SHELL_PAGE = '<title>q</title><div class="row post"></div>'


def test_search_proxy_carries_only_search_pages_and_probes_the_direct_route_rarely(monkeypatch, capsys):
    """Sdilej blocked searches from the uploaders-2 address while its detail pages and downloads work."""
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", lambda _seconds: None)
    clock = [1000.0]
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("sdilej_to_prehrajto.sdilej._next_direct_probe", 0.0)
    proxy = "http://proxy.example:8889"

    class BlockedDirectSession(FakeSession):
        def __init__(self):
            super().__init__()
            self.routes = []

        def get(self, url, **kwargs):
            proxied = kwargs.get("proxies") == {"http": proxy, "https": proxy}
            self.routes.append(("/s/" in url, proxied))
            if "/s/" in url and not proxied:
                return FakeResponse(SHELL_PAGE)
            return FakeSession.get(self, url, **kwargs)

    session = BlockedDirectSession()
    provider = SdilejProvider(session, None, search_proxy=proxy, request_gap_seconds=0)
    candidates = provider.search_by_quality("Film")
    assert candidates
    provider.refresh_approved(candidates[0])
    # The proxied search, one direct probe of the same search, then the direct detail page.
    assert session.routes == [(True, True), (True, False), (False, False)]
    assert "sdilej_direct_search_probe result=blocked" in capsys.readouterr().out

    clock[0] += 3600
    provider.search_by_quality("Film")
    assert session.routes[-1] == (True, True) and len(session.routes) == 4
    assert "sdilej_direct_search_probe" not in capsys.readouterr().out

    clock[0] += 6 * 3600
    BlockedDirectSession.get = lambda self, url, **kwargs: FakeSession.get(self, url, **kwargs)
    provider.search_by_quality("Film")
    assert "sdilej_direct_search_probe result=open" in capsys.readouterr().out


def test_search_proxy_comes_from_the_environment_and_is_off_by_default(monkeypatch):
    monkeypatch.delenv("SDILEJ_SEARCH_PROXY", raising=False)
    seen = []

    class RecordingSession(FakeSession):
        def get(self, url, **kwargs):
            seen.append("proxies" in kwargs)
            return FakeSession.get(self, url, **kwargs)

    monkeypatch.setattr("sdilej_to_prehrajto.sdilej.time.sleep", lambda _seconds: None)
    SdilejProvider(RecordingSession(), None).search_by_quality("Film")
    assert seen == [False]
    monkeypatch.setenv("SDILEJ_SEARCH_PROXY", "http://proxy.example:8889")
    assert SdilejProvider(RecordingSession(), None).search_proxy == "http://proxy.example:8889"
