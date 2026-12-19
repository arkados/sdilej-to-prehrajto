"""Rotation of Sdilej source accounts with encrypted, reused sessions.

Every pipeline process needs a Sdilej session. Logging in on each process start
makes Sdilej answer with HTTP 429, and the limit is shared by every uploader
using the account. With slots ``SDILEJ_1_EMAIL`` .. ``SDILEJ_5_PASSWORD`` and
``SDILEJ_SESSION_KEY`` each new session takes the next account and restores its
saved session. A fresh login happens only when no valid saved session exists.
An HTTP 429 pauses all accounts of the pool for at least 30 minutes.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import fcntl
import hashlib
import hmac
from http.cookiejar import Cookie
import json
import os
from pathlib import Path
import time
from tempfile import NamedTemporaryFile
from typing import Callable, Iterator, Mapping

from cryptography.fernet import Fernet, InvalidToken
import requests

from .http_recovery import retry_after_seconds
from .sdilej import BASE_URL, SdilejError, configure_client, login

MAX_SLOTS = 5
MIN_ACCOUNTS = 3
COOLDOWN_SECONDS = 1800


class SourceCooldown(SdilejError):
    def __init__(self, seconds: float):
        super().__init__(f"Sdilej login cooldown active ({seconds:.0f} seconds)")
        self.seconds = seconds


def _allowed(cookie: Cookie) -> bool:
    return cookie.domain.lstrip(".").lower() in {"sdilej.cz", "www.sdilej.cz"} and not cookie.is_expired()


def _write_json(path: Path, value) -> None:
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            json.dump(value, output)
            output.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def _read_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return default


class SavedSession:
    """One account's Sdilej cookies, encrypted with a key derived per account."""

    def __init__(self, directory: Path, key: str, email: str, password: str):
        master = base64.urlsafe_b64decode(key.encode())
        if len(master) != 32:
            raise ValueError("SDILEJ_SESSION_KEY must be 32 bytes in URL-safe base64")
        credentials = json.dumps([email.casefold(), password]).encode()
        secret = hmac.digest(master, b"sdilej-session-key/v1\0" + credentials, hashlib.sha256)
        name = hmac.digest(master, b"sdilej-session-name/v1\0" + credentials, hashlib.sha256).hex()[:32]
        self.cipher = Fernet(base64.urlsafe_b64encode(secret))
        self.path = directory / f"{name}.fernet"

    def load(self, client: requests.Session) -> bool:
        try:
            if self.path.is_symlink() or self.path.stat().st_size > 64 * 1024:
                return False
            for saved in json.loads(self.cipher.decrypt(self.path.read_bytes())):
                rest = saved.pop("_rest")
                cookie = Cookie(**saved, rest=rest)
                if _allowed(cookie):
                    client.cookies.set_cookie(cookie)
        except (FileNotFoundError, InvalidToken, TypeError, ValueError, KeyError):
            client.cookies.clear()
            return False
        return any(cookie.name == "SDILEJ" for cookie in client.cookies)

    def save(self, client: requests.Session) -> None:
        cookies = [dict(cookie.__dict__) for cookie in client.cookies if _allowed(cookie)]
        if not any(cookie["name"] == "SDILEJ" for cookie in cookies):
            return
        payload = self.cipher.encrypt(json.dumps(cookies, separators=(",", ":")).encode())
        with NamedTemporaryFile(dir=self.path.parent, delete=False) as output:
            pending = Path(output.name)
            try:
                output.write(payload)
                output.close()
                pending.chmod(0o600)
                pending.replace(self.path)
            finally:
                pending.unlink(missing_ok=True)

    def forget(self) -> None:
        self.path.unlink(missing_ok=True)


class SourceAccountPool:
    def __init__(
        self,
        directory: Path,
        key: str,
        accounts: list[tuple[str, str]],
        *,
        login_function: Callable[..., requests.Session] = login,
        new_client: Callable[[], requests.Session] = lambda: configure_client(requests.Session()),
        clock: Callable[[], float] = time.time,
    ):
        if len({email.casefold() for email, _ in accounts}) != len(accounts):
            raise ValueError("Sdilej rotation requires distinct accounts")
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.accounts = [(email, password, SavedSession(self.directory, key, email, password))
                         for email, password in accounts]
        self.cursor_path = self.directory / "cursor.json"
        self.cooldown_path = self.directory / "shared.cooldown"
        self.lock_path = self.directory / "login.lock"
        self.login_function = login_function
        self.new_client = new_client
        self.clock = clock

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self.lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def cooldown_remaining(self) -> float:
        return max(0.0, float(_read_json(self.cooldown_path, 0)) - self.clock())

    def _verified(self, client: requests.Session) -> bool:
        response = client.get(f"{BASE_URL}/nastaveni", allow_redirects=False, timeout=30)
        if response.status_code == 429:
            self._limited(response)
        return response.status_code == 200 and any(
            cookie.name == "SDILEJ" and _allowed(cookie) for cookie in client.cookies
        )

    def _limited(self, response: requests.Response | None) -> None:
        delay = max(COOLDOWN_SECONDS, (retry_after_seconds(response) or 0) if response is not None else 0)
        _write_json(self.cooldown_path, self.clock() + delay)
        print(f"sdilej_shared_cooldown seconds={delay:g}", flush=True)
        raise SourceCooldown(delay)

    def session(self) -> requests.Session:
        """Return a verified session of the next account in the rotation."""
        with self._locked():
            remaining = self.cooldown_remaining()
            if remaining > 0:
                raise SourceCooldown(remaining)
            slot = int(_read_json(self.cursor_path, 0)) % len(self.accounts)
            _write_json(self.cursor_path, (slot + 1) % len(self.accounts))
            email, password, saved = self.accounts[slot]
            client = self.new_client()
            if saved.load(client):
                if self._verified(client):
                    saved.save(client)
                    print(f"sdilej_auth slot={slot + 1} session=restored", flush=True)
                    return client
                saved.forget()
                client.close()
                client = self.new_client()
            # A login POST may reach Sdilej even when this process dies before
            # the answer, so fence every attempt with the shared cooldown.
            _write_json(self.cooldown_path, self.clock() + COOLDOWN_SECONDS)
            try:
                client = self.login_function(email, password, session=client)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 429:
                    self._limited(error.response)
                raise
            except SdilejError:
                # The verification GET retries 429 internally and then fails
                # without an exception carrying the response: keep the fence.
                raise
            self.cooldown_path.unlink(missing_ok=True)
            saved.save(client)
            print(f"sdilej_auth slot={slot + 1} session=created", flush=True)
            return client


def source_session_factory(env: Mapping[str, str] = os.environ) -> Callable[[], requests.Session]:
    """Return the callable that opens a Sdilej source session for this process."""
    slots = [slot for slot in range(1, MAX_SLOTS + 1) if env.get(f"SDILEJ_{slot}_EMAIL")]
    if not slots:
        email, password = env.get("SDILEJ_EMAIL", ""), env.get("SDILEJ_PASSWORD", "")
        return lambda: login(email, password)
    if slots != list(range(1, len(slots) + 1)) or len(slots) < MIN_ACCOUNTS:
        raise ValueError(f"Configure Sdilej slots 1..N without gaps, at least {MIN_ACCOUNTS}")
    accounts = []
    for slot in slots:
        password = env.get(f"SDILEJ_{slot}_PASSWORD", "")
        if not password:
            raise ValueError(f"SDILEJ_{slot}_PASSWORD is required")
        accounts.append((env[f"SDILEJ_{slot}_EMAIL"], password))
    key = env.get("SDILEJ_SESSION_KEY", "")
    if not key:
        raise ValueError("SDILEJ_SESSION_KEY is required with Sdilej account slots")
    directory = Path(env.get("SDILEJ_SESSION_DIR") or Path.home() / "sessions")
    pool = SourceAccountPool(directory, key, accounts)
    return pool.session
