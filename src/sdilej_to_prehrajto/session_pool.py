"""Round-robin pool of Sdilej.cz accounts with persisted logins.

Every account logs in at most once per cooldown window. The session cookies
are stored (0600, private directory outside the checkout) and reused by every
later request, so the provider never sees repeated logins from one name.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

import requests

from .sdilej import BASE_URL, SdilejError, login

LOGIN_COOLDOWN_SECONDS = 1800
MAX_ACCOUNTS = 9


class AllAccountsCoolingDown(SdilejError):
    pass


def accounts_from_env(env=None) -> list[tuple[str, str]]:
    """SDILEJ_EMAIL/PASSWORD plus optional SDILEJ_2_EMAIL ... SDILEJ_9_PASSWORD."""
    env = os.environ if env is None else env
    accounts = []
    for slot in range(1, MAX_ACCOUNTS + 1):
        prefix = "SDILEJ_" if slot == 1 else f"SDILEJ_{slot}_"
        email, password = env.get(prefix + "EMAIL", ""), env.get(prefix + "PASSWORD", "")
        if bool(email) != bool(password):
            raise SdilejError(f"{prefix}EMAIL and {prefix}PASSWORD must be set together")
        if email:
            accounts.append((email, password))
    if len({email.casefold() for email, _ in accounts}) != len(accounts):
        raise SdilejError("Sdilej accounts must be distinct")
    return accounts


def default_directory(env=None) -> Path:
    env = os.environ if env is None else env
    if env.get("SDILEJ_SESSION_DIR"):
        return Path(env["SDILEJ_SESSION_DIR"])
    base = env.get("STATE_DIRECTORY") or str(Path.home() / ".cache/sdilej-to-prehrajto")
    return Path(base.split(":")[0]) / "sessions"


class SessionPool:
    def __init__(self, directory, accounts, *, login_func=login, clock=time.time):
        if not accounts:
            raise SdilejError("SDILEJ_EMAIL and SDILEJ_PASSWORD are required")
        self.directory = Path(directory)
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.accounts = list(accounts)
        self._login = login_func
        self._clock = clock
        self.logins = 0

    def _path(self, index: int, suffix: str) -> Path:
        return self.directory / f"account{index}.{suffix}"

    def _write(self, path: Path, text: str) -> None:
        tmp = path.with_suffix(path.suffix + ".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        tmp.replace(path)

    def _cooldown_left(self, index: int) -> float:
        try:
            return float(self._path(index, "cooldown").read_text()) - self._clock()
        except (OSError, ValueError):
            return 0.0

    def _restore(self, index: int) -> requests.Session | None:
        try:
            cookies = json.loads(self._path(index, "cookies").read_text())
        except (OSError, ValueError):
            return None
        session = requests.Session()
        for cookie in cookies:
            session.cookies.set(**cookie)
        probe = session.get(f"{BASE_URL}/nastaveni", allow_redirects=False, timeout=30)
        if probe.status_code == 200 and "SDILEJ" in session.cookies:
            return session
        session.close()
        self._path(index, "cookies").unlink(missing_ok=True)
        return None

    def _save(self, index: int, session: requests.Session) -> None:
        cookies = [
            {"name": c.name, "value": c.value, "domain": c.domain, "path": c.path}
            for c in session.cookies if c.domain.lstrip(".").endswith("sdilej.cz")
        ]
        self._write(self._path(index, "cookies"), json.dumps(cookies))

    def _next_index(self) -> int:
        with (self.directory / "cursor.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            raw = lock.read().strip()
            cursor = int(raw) if raw.isdigit() else 0
            lock.seek(0)
            lock.truncate()
            lock.write(str(cursor + 1))
            return cursor % len(self.accounts)

    def session(self) -> requests.Session:
        """A logged-in session of the next account in rotation."""
        start = self._next_index()
        for offset in range(len(self.accounts)):
            index = (start + offset) % len(self.accounts)
            restored = self._restore(index)
            if restored is not None:
                return restored
            if self._cooldown_left(index) > 0:
                continue
            # Fence the attempt first: a POST may reach the provider even
            # when the process dies before the result is stored.
            self._write(self._path(index, "cooldown"),
                        str(self._clock() + LOGIN_COOLDOWN_SECONDS))
            email, password = self.accounts[index]
            fresh = self._login(email, password)
            self.logins += 1
            self._save(index, fresh)
            self._path(index, "cooldown").unlink(missing_ok=True)
            return fresh
        raise AllAccountsCoolingDown("All Sdilej accounts are in login cooldown")
