from __future__ import annotations

import html
import json
import mimetypes
import os
import re
import subprocess
import threading
import time
import unicodedata
import urllib.parse
from dataclasses import replace
from typing import Any, Callable

import requests
from bs4 import BeautifulSoup

from .http_recovery import request as http_request, retry_after_seconds
from .matching import classify_candidate
from .models import Candidate, Film, LanguageTier, MatchTier
from .ranking import (
    infer_video_codec,
    language_tier,
    quality_acceptable,
    rank_candidates,
    resolution_rank,
)
from .security import redact, safe_url
from .language import AudioSampleError, LanguageDetectionError, WhisperLanguageDetector


BASE_URL = "https://sdilej.cz"
LOGIN_PAGE = f"{BASE_URL}/prihlasit"
LOGIN_URL = f"{BASE_URL}/sql.php"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36"
)
VIDEO_URL_RE = re.compile(r"^https://sdilej\.cz/(?P<id>\d+)/")
VIDEO_EXTENSIONS = {"avi", "m2ts", "m4v", "mkv", "mov", "mp4", "mpeg", "mpg", "ts", "webm", "wmv"}
SIZE_RE = re.compile(
    r"(?P<value>\d+(?:[.,]\d+)?)\s*(?P<unit>KB|MB|GB)(?![A-Za-z])",
    re.I,
)
DURATION_RE = re.compile(r"(?:Délka:\s*)?(?P<time>\d{1,2}:\d{2}:\d{2})", re.I)
DIMENSIONS_RE = re.compile(r"(?P<width>\d{3,4})\s*[x×]\s*(?P<height>\d{3,4})", re.I)
PLAYER_URL_RE = re.compile(
    r"https://stream\d+\.sdilej\.cz/(?:sdilej_profi|download_free_stream)\.php\?[^\"'<> ]+",
    re.I,
)
FAST_REQUEST_TIMEOUT_SECONDS = 15
FAST_MEDIA_PROBE_TIMEOUT_SECONDS = 20
FAST_AUDIO_TIMEOUT_SECONDS = 40


class SdilejError(RuntimeError):
    def __init__(self, message: str, *, permanent: bool = False):
        super().__init__(redact(message))
        self.permanent = permanent


class LowLanguageConfidence(LanguageDetectionError):
    """The available audio samples have already been checked for this candidate."""


class DeepScanRequired(SdilejError):
    """The fast discovery lane found work that needs exhaustive verification."""


class DiscoveryBackoffActive(SdilejError):
    """The shared source cooldown exceeds this worker's remaining budget."""


class PremiumRequiredError(SdilejError):
    """The authenticated source account cannot access fast downloads."""


def slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(
        character for character in normalized if not unicodedata.combining(character)
    )
    normalized = normalized.lower().replace("'", "").replace("’", "")
    return re.sub(r"-+", "-", re.sub(r"[^a-z0-9]+", "-", normalized)).strip("-")


def parse_size(text: str) -> int | None:
    match = SIZE_RE.search(text)
    if not match:
        return None
    value = float(match.group("value").replace(",", "."))
    multiplier = {"kb": 1_000, "mb": 1_000_000, "gb": 1_000_000_000}[
        match.group("unit").lower()
    ]
    return int(value * multiplier)


def parse_duration(text: str) -> int | None:
    match = re.search(r"Délka:?\s*(?P<time>\d{1,2}:\d{2}:\d{2})", text, re.I)
    if not match:
        match = DURATION_RE.search(text)
    if not match:
        return None
    hours, minutes, seconds = [int(part) for part in match.group("time").split(":")]
    return hours * 3600 + minutes * 60 + seconds


def parse_resolution(text: str) -> tuple[int, int]:
    match = DIMENSIONS_RE.search(text)
    if match:
        return int(match.group("width")), int(match.group("height"))
    lowered = text.lower()
    if "4k" in lowered or "2160p" in lowered or "uhd" in lowered:
        return 3840, 2160
    if "1440p" in lowered:
        return 2560, 1440
    if "1080p" in lowered or "full hd" in lowered or "fullhd" in lowered:
        return 1920, 1080
    if "720p" in lowered or re.search(r"\bhd\b", lowered):
        return 1280, 720
    if "480p" in lowered:
        return 854, 480
    return 0, 0


def parse_search_html(html_text: str, query: str | None = None) -> list[Candidate]:
    soup = BeautifulSoup(html_text, "html.parser")
    results: list[Candidate] = []
    seen: set[str] = set()
    for box in soup.select("div.videobox"):
        anchor = box.select_one("a.webm-hover[href]") or box.select_one("a[href]")
        if anchor is None:
            continue
        url = urllib.parse.urljoin(BASE_URL, anchor.get("href", ""))
        match = VIDEO_URL_RE.match(url)
        if not match or match.group("id") in seen:
            continue
        title = html.unescape(anchor.get("title") or anchor.get_text(" ", strip=True))
        extension = urllib.parse.urlsplit(url).path.rsplit(".", 1)[-1].lower()
        if extension not in VIDEO_EXTENSIONS:
            continue
        seen.add(match.group("id"))
        metadata = box.get_text(" ", strip=True)
        width, height = parse_resolution(metadata)
        results.append(
            Candidate(
                source_id=match.group("id"),
                url=url,
                title=title,
                size_bytes=parse_size(metadata),
                duration_sec=parse_duration(metadata),
                width=width,
                height=height,
                query=query,
            )
        )
    return results


def parse_detail_html(html_text: str, candidate: Candidate) -> Candidate:
    soup = BeautifulSoup(html_text, "html.parser")
    heading = soup.select_one("h1")
    filename = heading.get_text(" ", strip=True) if heading else candidate.title
    page_text = soup.get_text(" ", strip=True)
    width, height = parse_resolution(page_text)
    fast_link = next(
        (
            urllib.parse.urljoin(BASE_URL, anchor.get("href", ""))
            for anchor in soup.select("a[href]")
            # The current site wraps "rychle" in a nested span, so relying on
            # one flattened text node rejects a valid authenticated download.
            if " ".join(anchor.stripped_strings).casefold() == "stáhnout rychle"
            and "sdilej_profi.php" in anchor.get("href", "")
        ),
        None,
    )
    if not fast_link:
        # A missing file or an unexpected response is not evidence that the
        # entire account lost its entitlement. Only an explicit purchase
        # button should stop all source workers.
        premium_required = any(
            " ".join(anchor.stripped_strings).casefold() == "stáhnout rychle"
            and urllib.parse.urlparse(anchor.get("href", "")).path.rstrip("/") == "/cenik"
            for anchor in soup.select("a[href]")
        )
        if premium_required:
            raise PremiumRequiredError(
                "Authenticated fast download link is unavailable; premium login is required"
            )
        raise SdilejError(
            f"Source detail has no authenticated download link; source_id={candidate.source_id}"
        )
    player_match = PLAYER_URL_RE.search(html.unescape(html_text))
    # Some downloadable originals have no browser-player rendition. Sample
    # their original audio through the authenticated fast-download URL; the
    # detector retains the same bounded extraction and language checks.
    sample_url = player_match.group(0).replace("&amp;", "&") if player_match else fast_link
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return replace(
        candidate,
        title=filename,
        size_bytes=parse_size(page_text) or candidate.size_bytes,
        duration_sec=parse_duration(page_text) or candidate.duration_sec,
        width=width or candidate.width,
        height=height or candidate.height,
        filename=filename,
        mime_type=mime_type,
        video_codec=infer_video_codec(filename) or candidate.video_codec,
        download_url=fast_link,
        sample_url=sample_url,
    )


def probe_media(download_url: str | None, *, timeout: float = 60) -> dict[str, Any]:
    """Read original metadata through HTTP ranges without downloading the film."""
    if not download_url:
        return {}
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height:format=duration",
                "-of",
                "json",
                download_url,
            ],
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if result.returncode:
            return {}
        payload = json.loads(result.stdout)
        stream = (payload.get("streams") or [{}])[0]
        codec = stream.get("codec_name")
        duration = (payload.get("format") or {}).get("duration")
        return {
            "video_codec": {"hevc": "h265", "avc": "h264"}.get(codec, codec),
            "width": int(stream.get("width") or 0),
            "height": int(stream.get("height") or 0),
            "duration_sec": int(float(duration)) if duration else None,
        }
    except (OSError, subprocess.SubprocessError, ValueError, json.JSONDecodeError):
        return {}


class _SdilejIPv6Adapter(requests.adapters.HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        super().init_poolmanager(
            connections, maxsize, block=block, source_address=("::", 0), **pool_kwargs,
        )


def configure_client(client: requests.Session) -> requests.Session:
    if os.environ.get("SDILEJ_WEB_IPV6") == "1":
        adapter = _SdilejIPv6Adapter()
        client.mount(f"{BASE_URL}/", adapter)
        client.mount("https://www.sdilej.cz/", adapter)
    client.headers.update({"User-Agent": USER_AGENT})
    return client


def login(
    email: str,
    password: str,
    *,
    session: requests.Session | None = None,
) -> requests.Session:
    if not email or not password:
        raise SdilejError("SDILEJ_EMAIL and SDILEJ_PASSWORD are required")
    client = configure_client(session or requests.Session())
    prime = http_request(
        lambda: client.get(LOGIN_PAGE, timeout=30),
        phase="source_login_page",
        retry_safe=True,
    )
    prime.raise_for_status()
    # Verify the session directly instead of downloading the landing page
    # reached by the login redirect. Its body can fail after login succeeded.
    response = client.post(
        LOGIN_URL,
        data={"login": email, "heslo": password},
        headers={"Referer": LOGIN_PAGE},
        allow_redirects=False,
        timeout=30,
    )
    response.raise_for_status()
    profile = http_request(
        lambda: client.get(f"{BASE_URL}/nastaveni", allow_redirects=False, timeout=30),
        phase="source_login_verify",
        retry_safe=True,
    )
    if profile.status_code != 200 or "SDILEJ" not in client.cookies:
        raise SdilejError("Sdilej.cz login verification failed")
    return client


def _is_search_results_shell(soup: BeautifulSoup) -> bool:
    """Recognise the normal results layout whose results container is empty.

    Sdilej.cz serves this shell without the "nothing found" notice both for
    some genuine misses and, since December 2026, for searches it refuses to
    answer (Pelisky, Titanic and The Shawshank Redemption all came back as an
    empty shell from Forpsi while the same URL listed hundreds of files
    elsewhere). The shell therefore proves nothing about the film.
    """
    has_quality_filter = soup.select_one(
        'select.sj-select-input option[value$="/s/-6-4k"]'
    ) is not None
    return has_quality_filter and soup.select_one("div.row.post") is not None


# Every search for the film returned the explicit "nothing found" notice.
EMPTY_SEARCH_NOTICE_REASON = "no_search_results_notice"


# Consecutive empty result shells that mark the search address as blocked,
# and the shared pause that follows (doubling while the block persists).
EMPTY_SHELL_STREAK = 3
EMPTY_SHELL_BACKOFF_SECONDS = 900
EMPTY_SHELL_MAX_BACKOFF_SECONDS = 3600


class DiscoveryThrottle:
    """Share source-site pacing and outage backoff across discovery workers."""

    def __init__(self):
        self.lock = threading.RLock()
        self.last_request = 0.0
        self.last_search = float("-inf")
        self.retry_after = 0.0
        self.rate_limit_until = 0.0
        self.search_failures = 0
        self.last_search_failure: float | None = None
        self.empty_shells = 0
        self.shell_backoffs = 0

    def search_shell(self) -> None:
        """Pause every worker after a streak of empty result shells.

        Sdilej answers a search from an address it is throttling with the
        normal layout and an empty results container. One such page can be a
        genuine miss, but a streak from different queries means the address is
        blocked; searching on only keeps the block in place.
        """
        with self.lock:
            self.empty_shells += 1
            if self.empty_shells < EMPTY_SHELL_STREAK:
                return
            now = time.monotonic()
            delay = min(EMPTY_SHELL_MAX_BACKOFF_SECONDS,
                        EMPTY_SHELL_BACKOFF_SECONDS * 2 ** self.shell_backoffs)
            self.shell_backoffs += 1
            self.empty_shells = 0
            self.last_search_failure = now
            self.retry_after = max(self.retry_after, now + delay)
            print(f"source_search_blocked_backoff_seconds={delay:g}", flush=True)

    def search_failed(self, *, retry_after: float = 0, rate_limited: bool = False) -> None:
        with self.lock:
            now = time.monotonic()
            self.last_search_failure = now
            self.search_failures = min(self.search_failures + 1, 4)
            delay = max(retry_after, min(300, 60 * 2 ** (self.search_failures - 1)))
            self.retry_after = max(self.retry_after, now + delay)
            if rate_limited:
                self.rate_limit_until = max(self.rate_limit_until, now + delay)
            print(f"source_search_backoff_seconds={delay:g}", flush=True)

    def search_succeeded(self, started_at: float) -> None:
        with self.lock:
            # A request already in flight when a peer was throttled cannot
            # establish that the source has recovered.
            if self.last_search_failure is None or started_at > self.last_search_failure:
                self.search_failures = 0
                self.empty_shells = 0
                self.shell_backoffs = 0


DIRECT_SEARCH_PROBE_SECONDS = 6 * 3600
_direct_probe_lock = threading.Lock()
_next_direct_probe = 0.0


def search_page_status(html_text: str) -> str:
    """``open`` when a search page has result rows or the explicit no-results notice, else ``blocked``."""
    soup = BeautifulSoup(html_text, "html.parser")
    if soup.select_one("div.videobox") is not None or "Na tvůj dotaz jsme nic nenašli" in soup.get_text(" ", strip=True):
        return "open"
    return "blocked"


class SdilejProvider:
    def __init__(
        self,
        session: requests.Session,
        language_detector,
        *,
        max_candidates: int | None = None,
        discovery_timeout_seconds: float = 300,
        allow_unresolved_fallback: bool = False,
        fast_lane: bool = False,
        catalog_selection: bool = False,
        prepare_deadline_monotonic: float | None = None,
        minimum_language_probability: float = 0.65,
        request_gap_seconds: float = 2.0,
        discovery_throttle: DiscoveryThrottle | None = None,
        media_probe: Callable[[str | None], dict[str, Any]] = probe_media,
        search_proxy: str | None = None,
        direct_probe_seconds: float = DIRECT_SEARCH_PROBE_SECONDS,
        search_gap_seconds: float | None = None,
    ):
        self.session = session
        # Search pages only; detail pages, logins and downloads keep the direct route.
        self.search_proxy = (
            search_proxy if search_proxy is not None
            else os.environ.get("SDILEJ_SEARCH_PROXY") or None
        )
        self.direct_probe_seconds = direct_probe_seconds
        self.language_detector = language_detector
        self.max_candidates = max_candidates
        self.discovery_timeout_seconds = discovery_timeout_seconds
        self.allow_unresolved_fallback = allow_unresolved_fallback
        self.fast_lane = fast_lane
        self.catalog_selection = catalog_selection
        self.prepare_deadline_monotonic = prepare_deadline_monotonic
        self._discovery_deadline: float | None = None
        self._last_discovery_request_at = float("-inf")
        self.minimum_language_probability = minimum_language_probability
        self.request_gap_seconds = request_gap_seconds
        # Minimum spacing of search pages across all workers. A fixed server
        # address gets its searches blocked by Sdilej at the 2 s request gap
        # that suited fresh GitHub runner addresses.
        self.search_gap_seconds = (
            search_gap_seconds if search_gap_seconds is not None
            else float(os.environ.get("SDILEJ_SEARCH_GAP_SECONDS") or 0)
        )
        self.media_probe = media_probe
        self.discovery_throttle = discovery_throttle or DiscoveryThrottle()

    def _verification_timeout(self, ceiling: float) -> float:
        if self._discovery_deadline is None:
            return ceiling
        remaining = self._discovery_deadline - time.monotonic()
        if remaining <= 0:
            if self.fast_lane:
                raise DeepScanRequired("Fast discovery budget exhausted")
            raise SdilejError("Discovery deadline expired before verification completed")
        return min(remaining, ceiling)

    def _verify_candidate(self, film: Film, candidate: Candidate) -> Candidate | None:
        detail = parse_detail_html(self._get(candidate.url).text, candidate)
        if self.media_probe is probe_media:
            probe_limit = FAST_MEDIA_PROBE_TIMEOUT_SECONDS if self.fast_lane else 60
            media = probe_media(detail.download_url, timeout=self._verification_timeout(probe_limit))
            if self.fast_lane and not all(
                media.get(key) for key in ("width", "height", "duration_sec")
            ):
                self._verification_timeout(probe_limit)
                raise DeepScanRequired("Original media metadata needs deep review")
        else:
            media = self.media_probe(detail.download_url)
        self._verification_timeout(60)
        detail.video_codec = media.get("video_codec") or detail.video_codec
        detail.width = int(media.get("width") or detail.width)
        detail.height = int(media.get("height") or detail.height)
        detail.duration_sec = int(media.get("duration_sec") or detail.duration_sec or 0)
        verified_match = classify_candidate(
            film,
            detail.title,
            duration_sec=detail.duration_sec,
        )
        detail.match_tier = verified_match.tier
        detail.match_evidence = verified_match.evidence
        if verified_match.tier not in (MatchTier.STRONG, MatchTier.SOLID):
            if verified_match.reason == "wrong_runtime" and not media.get("duration_sec"):
                # The listing and detail page can report a truncated runtime.
                # An unavailable probe cannot establish that the file is short.
                raise SdilejError(
                    f"Original media runtime unavailable; source_id={candidate.source_id}"
                )
            return None
        if not quality_acceptable(detail):
            return None
        detector = self.language_detector
        deadline = self._discovery_deadline
        detect_options = {}
        if deadline is not None:
            if self.fast_lane:
                detect_options["deadline"] = min(deadline, time.monotonic() + FAST_AUDIO_TIMEOUT_SECONDS)
            elif isinstance(detector, WhisperLanguageDetector):
                detect_options["deadline"] = deadline
        try:
            language, probability = detector.detect(detail.sample_url, **detect_options)
        except AudioSampleError:
            if self.fast_lane and self._discovery_deadline is not None:
                raise DeepScanRequired("Audio sampling requires deep review") from None
            self._verification_timeout(60)
            if not detail.download_url or detail.sample_url == detail.download_url:
                raise
            # A broken browser rendition does not invalidate the downloadable
            # original. Keep the same bounded sampling and confidence checks.
            print(f"source_audio_fallback film_id={film.cr_film_id} "
                  f"source_id={candidate.source_id} endpoint=original", flush=True)
            detail.sample_url = detail.download_url
            language, probability = detector.detect(detail.sample_url, **detect_options)
        hint = audio_language_hint(detail.filename)
        low_confidence = probability < self.minimum_language_probability
        resampled = False
        if low_confidence or (hint and language_tier(language) != language_tier(hint)):
            if self.fast_lane and self._discovery_deadline is not None:
                raise DeepScanRequired("Audio consensus requires deep review")
            consensus = getattr(detector, "detect_consensus", None)
            if consensus:
                # An intro with little speech is not evidence that the entire
                # film is unverifiable. Sample dispersed sections just as for
                # filename conflicts, retaining the same confidence threshold.
                resampled = True
                language, probability = consensus(
                    detail.sample_url,
                    detail.duration_sec,
                    initial=(language, probability),
                    preferred_language=hint,
                    **detect_options,
                )
        detail.audio_language = language
        detail.language_probability = probability
        detail.language_evidence = (
            ("whisper_multisample_low_confidence" if low_confidence
             else "whisper_multisample_filename_conflict")
            if resampled else "whisper_remote_sample"
        )
        if resampled:
            print(f"source_language_resampled film_id={film.cr_film_id} "
                  f"source_id={candidate.source_id} evidence={detail.language_evidence} "
                  f"confidence={probability:.3f}", flush=True)
        if probability < self.minimum_language_probability:
            # An uncertain language sample is not proof that a higher-resolution
            # source is unsuitable. Treat it as retryable so discovery never
            # silently falls back to a lower quality tier.
            raise LowLanguageConfidence("Whisper language confidence is too low")
        detail.language_tier = language_tier(language)
        self._verification_timeout(60)
        return detail

    def _get(
        self, url: str, *, session: requests.Session | None = None, search: bool = False
    ) -> requests.Response:
        # Upload workers use independent authenticated sessions. Serializing
        # those detail refreshes behind the discovery rate-limit lock turns one
        # slow 45-second request into a several-minute six-worker startup gap.
        # Keep discovery throttled, but allow independent worker sessions to
        # refresh their already-approved source URLs concurrently.
        if session is not None:
            try:
                response = session.get(url, timeout=45)
                response.raise_for_status()
            except requests.RequestException as error:
                status = getattr(error.response, "status_code", None)
                raise SdilejError(f"Request failed for {safe_url(url)} (HTTP {status})") from None
            return response
        throttle = self.discovery_throttle
        deadline = self._discovery_deadline
        request_timeout = FAST_REQUEST_TIMEOUT_SECONDS if self.fast_lane else 45
        while True:
            with throttle.lock:
                now = time.monotonic()
                cooldown_until = max(throttle.rate_limit_until, throttle.retry_after if search else 0)
                next_request = max(throttle.last_request + self.request_gap_seconds, cooldown_until)
                if search:
                    next_request = max(next_request, throttle.last_search + self.search_gap_seconds)
                if deadline is not None and max(now, next_request) >= deadline:
                    if cooldown_until >= deadline:
                        raise DiscoveryBackoffActive("Shared source cooldown exceeds discovery budget")
                    error_type = DeepScanRequired if self.fast_lane else SdilejError
                    raise error_type("Discovery deadline expired before source request")
                wait = next_request - now
                if wait <= 0:
                    timeout = request_timeout if deadline is None else min(request_timeout, deadline - now)
                    # Sessions are per worker. Reserve only the request start
                    # here so a stalled peer cannot hold the limiter.
                    self._last_discovery_request_at = throttle.last_request = now
                    if search:
                        throttle.last_search = now
                    break
            time.sleep(wait)
        route = {}
        if search and self.search_proxy:
            route = {"proxies": {"http": self.search_proxy, "https": self.search_proxy}}
        try:
            response = self.session.get(url, timeout=timeout, **route)
            response.raise_for_status()
        except requests.RequestException as error:
            status = getattr(error.response, "status_code", None)
            if status == 429:
                throttle.search_failed(
                    retry_after=retry_after_seconds(error.response) or 0, rate_limited=True,
                )
                with throttle.lock:
                    if deadline is not None and throttle.rate_limit_until >= deadline:
                        raise DiscoveryBackoffActive("Shared source cooldown exceeds discovery budget") from None
            raise SdilejError(f"Request failed for {safe_url(url)} (HTTP {status})") from None
        if self.fast_lane:
            self._verification_timeout(45)
        return response

    def search(self, query: str, quality: str | None = None) -> list[Candidate]:
        suffix = f"--{quality}" if quality else ""
        url = f"{BASE_URL}/{slugify(query)}/s/{suffix}"
        return parse_search_html(self._get(url, search=True).text, query=query)

    def search_by_quality(self, query: str) -> list[Candidate]:
        url = f"{BASE_URL}/{slugify(query)}/s/-6"
        response = self._get(url, search=True)
        soup = BeautifulSoup(response.text, "html.parser")
        rows = parse_search_html(response.text, query=query)
        if not rows and not soup.select("div.videobox"):
            # A challenge, rate-limit page or expired-session redirect is not
            # proof that a film has no sources. Only accept an explicit empty
            # search response from the source site.
            if "Na tvůj dotaz jsme nic nenašli" not in soup.get_text(" ", strip=True):
                if _is_search_results_shell(soup):
                    # Inconclusive for this query; a streak of them pauses all
                    # workers (see DiscoveryThrottle.search_shell).
                    self.discovery_throttle.search_shell()
                    raise SdilejError(
                        "Unrecognized search response; results container is "
                        "empty without a no-results notice"
                    )
                self.discovery_throttle.search_failed()
                title = soup.title.get_text(" ", strip=True)[:120] if soup.title else "missing"
                for element in soup.select("script, style, header, footer, form"):
                    element.decompose()
                visible = soup.get_text(" ", strip=True)
                marker = visible.find("Kvalita")
                excerpt = visible[marker:marker + 650] if marker >= 0 else "no search controls"
                raise SdilejError(
                    f"Unrecognized search response; refusing empty result; title={title!r}; "
                    f"bytes={len(response.text)}; notice={excerpt}"
                )
        self.discovery_throttle.search_succeeded(self._last_discovery_request_at)
        if self.search_proxy:
            self._probe_direct_search(url)
        return rows

    def _probe_direct_search(self, url: str) -> None:
        """Occasionally repeat one proxied search directly and log whether the direct route works again."""
        global _next_direct_probe
        with _direct_probe_lock:
            now = time.monotonic()
            if now < _next_direct_probe:
                return
            _next_direct_probe = now + self.direct_probe_seconds
        try:
            response = self.session.get(url, timeout=45)
            response.raise_for_status()
            result = search_page_status(response.text)
        except requests.RequestException as error:
            result = f"http_{getattr(error.response, 'status_code', None)}"
        except Exception as error:  # noqa: BLE001 - the probe must never break a search
            result = f"error_{type(error).__name__}"
        print(f"sdilej_direct_search_probe result={result}", flush=True)

    def refresh_approved(
        self,
        candidate: Candidate,
        *,
        session: requests.Session | None = None,
    ) -> Candidate:
        """Refresh expiring URLs without repeating search or language analysis."""
        return parse_detail_html(
            self._get(candidate.url, session=session).text, candidate
        )

    def _select_catalog_source(self, film: Film, matches: list[Candidate]) -> list[Candidate]:
        if len(matches) > 1:
            if any(not candidate.resolution_pixels for candidate in matches):
                return []
            matches = sorted(
                matches,
                key=lambda candidate: (
                    resolution_rank(candidate.width, candidate.height),
                    candidate.resolution_pixels,
                ),
                reverse=True,
            )

        for candidate in matches:
            try:
                detail = self.refresh_approved(candidate)
                match = classify_candidate(film, detail.title, duration_sec=detail.duration_sec)
                if match.tier not in (MatchTier.STRONG, MatchTier.SOLID):
                    raise SdilejError("Catalog source detail did not confirm the film identity")
            except (PremiumRequiredError, DeepScanRequired, DiscoveryBackoffActive):
                raise
            except SdilejError:
                if self.fast_lane:
                    raise DeepScanRequired("Catalog source availability needs deep review") from None
                continue
            detail.match_tier = match.tier
            detail.match_evidence = match.evidence
            detail.catalog_selected = True
            return [detail]
        return []

    def discover(self, film: Film, *, previous_source: Candidate | None = None) -> list[Candidate]:
        deadline = time.monotonic() + self.discovery_timeout_seconds
        if self.prepare_deadline_monotonic is not None:
            deadline = min(deadline, self.prepare_deadline_monotonic)
        self._discovery_deadline = deadline
        try:
            return self._discover(film, previous_source, deadline)
        finally:
            self._discovery_deadline = None

    def _discover(
        self, film: Film, previous_source: Candidate | None, deadline: float,
    ) -> list[Candidate]:
        seen_sources: set[str] = set()
        matched_by_rank: dict[int, list[Candidate]] = {}
        resolved: list[Candidate] = []
        search_failure: SdilejError | None = None
        self.empty_reason = None
        uncertain_language = False
        searched_slugs: set[str] = set()
        verification_failed = False
        inspected = 0
        found_catalog_matches = False

        def consider(candidate: Candidate) -> bool:
            if candidate.source_id in seen_sources:
                return False
            seen_sources.add(candidate.source_id)
            matched = classify_candidate(film, candidate.title, duration_sec=candidate.duration_sec)
            if matched.reason == "wrong_runtime":
                # The search list can truncate the runtime. The original-media
                # probe still checks it before the candidate can be accepted.
                title_match = classify_candidate(film, candidate.title)
                if title_match.tier == MatchTier.SOLID and title_match.evidence.get("title_contains_alias"):
                    matched = title_match
            candidate.match_tier = matched.tier
            candidate.match_evidence = matched.evidence
            if matched.tier in (MatchTier.STRONG, MatchTier.SOLID):
                rank = resolution_rank(candidate.width, candidate.height)
                matched_by_rank.setdefault(rank, []).append(candidate)
                return True
            return False

        def ordered_candidates(rank: int) -> list[Candidate]:
            return sorted(
                matched_by_rank[rank],
                key=lambda item: (item.size_bytes or 0, item.source_id),
            )

        def verify_fast_matches() -> list[Candidate]:
            nonlocal inspected
            for rank in sorted(matched_by_rank, reverse=True):
                for candidate in ordered_candidates(rank):
                    self._verification_timeout(60)
                    if self.max_candidates is not None and inspected >= self.max_candidates:
                        raise DeepScanRequired("Candidate limit reached before verification completed")
                    inspected += 1
                    try:
                        detail = self._verify_candidate(film, candidate)
                    except (PremiumRequiredError, DeepScanRequired, DiscoveryBackoffActive):
                        raise
                    except (SdilejError, LanguageDetectionError, requests.RequestException):
                        raise DeepScanRequired("Source verification needs deep review") from None
                    if detail is not None:
                        if not rank_candidates([detail]):
                            raise DeepScanRequired("Source verification is inconclusive")
                        return [detail]
            matched_by_rank.clear()
            return []

        titles = dict.fromkeys(
            item for item in film.titles if slugify(item)
        )
        if not titles:
            # Non-Latin titles can normalize to an empty path. Never interpret
            # the homepage (or a year-only search) as a film search result.
            raise SdilejError("No searchable title after source URL normalization")

        def query_variants(title: str) -> tuple[str, ...]:
            if not film.year:
                return (title,)
            with_year = f"{title} {film.year}"
            if self.catalog_selection:
                return title, with_year
            return with_year, title

        queries = (query for title in titles for query in query_variants(title))
        for query in queries:
            slug = slugify(query)
            if slug in searched_slugs:
                continue
            now = time.monotonic()
            if now >= deadline:
                bounded_lane = self.fast_lane or self.max_candidates is not None
                error_type = DeepScanRequired if bounded_lane else SdilejError
                raise error_type("Discovery deadline expired before search completed")
            # A paused search must not consume the deep lane's time for checking
            # candidates from earlier results or a previous source checkpoint.
            if self.allow_unresolved_fallback and self.max_candidates is None and (
                matched_by_rank or previous_source is not None
            ):
                with self.discovery_throttle.lock:
                    search_paused = self.discovery_throttle.retry_after > now
                if search_paused:
                    search_failure = search_failure or SdilejError("Source search cooldown is active")
                    break
            searched_slugs.add(slug)
            try:
                results = self.search_by_quality(query)
            except (PremiumRequiredError, DeepScanRequired, DiscoveryBackoffActive):
                raise
            except SdilejError as error:
                if error.permanent:
                    raise
                if self.fast_lane:
                    raise DeepScanRequired("Source search needs deep review") from None
                # Keep the candidates from valid pages when an alias fails.
                search_failure = error
                continue
            matches = [candidate for candidate in results if consider(candidate)]
            if self.fast_lane and self.catalog_selection:
                if len(matches) == 1:
                    return self._select_catalog_source(film, matches)
                raise DeepScanRequired("Catalog search needs source selection or another title")
            if self.catalog_selection and matches and not found_catalog_matches:
                found_catalog_matches = True
                selected = self._select_catalog_source(film, matches)
                if selected:
                    return selected
            if self.fast_lane:
                verified = verify_fast_matches()
                if verified:
                    return verified
        if previous_source is not None:
            consider(previous_source)
        if self.fast_lane:
            verified = verify_fast_matches()
            if verified:
                return verified

        if search_failure is not None:
            if not matched_by_rank:
                raise search_failure
            if self.max_candidates is not None:
                raise DeepScanRequired("A search variant failed after candidates were found")
            if not self.allow_unresolved_fallback:
                raise search_failure
            print(f"source_search_partial film_id={film.cr_film_id}", flush=True)

        def finish_verification_deadline() -> list[Candidate]:
            # The deep lane explicitly permits a verified fallback when some
            # candidates remain unresolved. Its deadline must not discard all
            # previously verified sources and repeat the same scan forever.
            # Fast scans still defer to the deep lane, and empty scans fail.
            if self.allow_unresolved_fallback and self.max_candidates is None and resolved:
                print(f"source_discovery_partial film_id={film.cr_film_id} "
                      f"reason=deadline verified_candidates={len(resolved)}", flush=True)
                return resolved
            error_type = DeepScanRequired if self.max_candidates is not None else SdilejError
            raise error_type("Discovery deadline expired before verification completed")

        for minimum_tier_rank in sorted(matched_by_rank, reverse=True):
            unresolved_in_tier = False
            for candidate in ordered_candidates(minimum_tier_rank):
                if time.monotonic() >= deadline:
                    return finish_verification_deadline()
                if self.max_candidates is not None and inspected >= self.max_candidates:
                    # A partial result is not safe to upload: an unchecked
                    # candidate may still have Czech audio or better quality.
                    raise DeepScanRequired(
                        "Candidate limit reached before verification completed"
                    )
                inspected += 1
                detail = None
                verification_completed = False
                # A broken remote media endpoint is usually deterministic. Two
                # attempts cover a transient failure without blocking source
                # preparation for tens of minutes on the same candidate.
                for _attempt in range(2):
                    if time.monotonic() >= deadline:
                        return finish_verification_deadline()
                    try:
                        detail = self._verify_candidate(film, candidate)
                        verification_completed = True
                        break
                    except (PremiumRequiredError, DeepScanRequired, DiscoveryBackoffActive):
                        raise
                    except LowLanguageConfidence:
                        uncertain_language = True
                        break
                    except (
                        SdilejError,
                        LanguageDetectionError,
                        requests.RequestException,
                    ):
                        continue
                if not verification_completed:
                    if time.monotonic() >= deadline:
                        return finish_verification_deadline()
                    verification_failed = True
                    unresolved_in_tier = True
                    continue
                if detail is None:
                    continue
                resolved.append(detail)
                # This tier is ordered from smallest to largest. Once Czech audio
                # passes the quality floor, no later candidate can outrank it.
                if (
                    detail.language_tier == LanguageTier.CZECH_AUDIO
                    and resolution_rank(detail.width, detail.height)
                    >= minimum_tier_rank
                    and not unresolved_in_tier
                ):
                    return resolved
            if unresolved_in_tier:
                # A failed 4K (or other higher-tier) verification leaves its
                # language unknown. Falling through could upload 1080p even
                # though that unresolved source is Czech 4K. Defer the film and
                # retry it in a later preparation pass instead.
                if not self.allow_unresolved_fallback:
                    error_type = (
                        DeepScanRequired
                        if self.max_candidates is not None
                        else SdilejError
                    )
                    raise error_type(
                        "Audio language remains uncertain after sampling" if uncertain_language else
                        "A preferred quality tier could not be fully verified"
                    )
        if search_failure is not None and not resolved:
            raise search_failure
        if uncertain_language and not resolved:
            raise SdilejError("Audio language remains uncertain after sampling")
        if verification_failed and not resolved:
            raise SdilejError("Candidate verification failed; no source was ruled out conclusively")
        if not resolved:
            if not seen_sources:
                self.empty_reason = EMPTY_SEARCH_NOTICE_REASON
            elif not matched_by_rank and not inspected:
                self.empty_reason = "no_matching_listing"
            else:
                self.empty_reason = "media_rejected"
        return resolved

def audio_language_hint(filename: str | None) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", " ", (filename or "").lower()).strip()
    if re.search(r"\b(?:cz|cze|czech|cesky)\s+(?:tit|titulky|sub)\b", normalized):
        return None
    if re.search(r"\b(?:cz|cze|czech|cesky)(?:\s+(?:dab|dabing|dubbing))?\b", normalized):
        return "cs"
    if re.search(r"\b(?:sk|svk|slovak)(?:\s+(?:dab|dabing|dubbing))?\b", normalized):
        return "sk"
    return None
