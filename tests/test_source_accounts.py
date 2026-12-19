import base64
import json

import pytest
import requests

from sdilej_to_prehrajto import source_accounts
from sdilej_to_prehrajto.source_accounts import SourceAccountPool, SourceCooldown, source_session_factory

KEY = base64.urlsafe_b64encode(bytes(range(32))).decode()
ACCOUNTS = [("one@example.test", "p1"), ("two@example.test", "p2"), ("three@example.test", "p3")]


class Response:
    def __init__(self, status_code):
        self.status_code = status_code
        self.headers = {}


class FakeSdilej:
    """Accepts a session cookie per account; counts fresh logins."""

    def __init__(self):
        self.logins = []
        self.valid = set()
        self.profile_status = None

    def client(self):
        fake = self
        session = requests.Session()

        def get(url, **_kwargs):
            if fake.profile_status:
                return Response(fake.profile_status)
            token = session.cookies.get("SDILEJ", domain="sdilej.cz")
            return Response(200 if token in fake.valid else 302)

        session.get = get
        return session

    def login(self, email, password, *, session):
        self.logins.append(email)
        if self.profile_status == 429:
            raise requests.HTTPError(response=Response(429))
        token = f"{email}:{len(self.logins)}"
        self.valid.add(token)
        session.cookies.set("SDILEJ", token, domain="sdilej.cz", path="/")
        return session


def pool(tmp_path, fake, clock=lambda: 1000.0):
    return SourceAccountPool(tmp_path, KEY, ACCOUNTS, login_function=fake.login,
                             new_client=fake.client, clock=clock)


def test_sessions_rotate_over_the_accounts_and_are_reused_across_processes(tmp_path, capsys):
    fake = FakeSdilej()
    first = pool(tmp_path, fake)
    tokens = [first.session().cookies.get("SDILEJ", domain="sdilej.cz") for _ in range(3)]
    assert fake.logins == [email for email, _ in ACCOUNTS]
    assert [token.split(":")[0] for token in tokens] == fake.logins

    # A new process (new pool) restores the saved sessions instead of logging in.
    second = pool(tmp_path, fake)
    reused = [second.session().cookies.get("SDILEJ", domain="sdilej.cz") for _ in range(6)]
    assert fake.logins == [email for email, _ in ACCOUNTS]
    assert reused == tokens + tokens
    output = capsys.readouterr().out
    assert output.count("session=created") == 3
    assert output.count("session=restored") == 6
    assert "example.test" not in output
    for path in tmp_path.glob("*.fernet"):
        assert b"example.test" not in path.read_bytes()
        assert b"SDILEJ" not in path.read_bytes()


def test_an_expired_saved_session_logs_in_only_that_account_again(tmp_path):
    fake = FakeSdilej()
    accounts = pool(tmp_path, fake)
    for _ in range(3):
        accounts.session()
    fake.valid.discard(f"{ACCOUNTS[0][0]}:1")
    accounts.session()
    accounts.session()
    assert fake.logins == [email for email, _ in ACCOUNTS] + [ACCOUNTS[0][0]]


def test_http_429_pauses_every_account_without_another_login(tmp_path):
    fake = FakeSdilej()
    now = [1000.0]
    accounts = pool(tmp_path, fake, clock=lambda: now[0])
    accounts.session()
    fake.profile_status = 429
    with pytest.raises(SourceCooldown) as limited:
        accounts.session()
    assert limited.value.seconds >= 1800
    fake.profile_status = None
    now[0] += 600
    with pytest.raises(SourceCooldown):
        accounts.session()
    assert fake.logins == [ACCOUNTS[0][0], ACCOUNTS[1][0]]
    now[0] += 1300
    accounts.session()
    assert fake.logins == [ACCOUNTS[0][0], ACCOUNTS[1][0], ACCOUNTS[2][0]]


def test_a_login_attempt_that_never_answers_keeps_the_fence(tmp_path):
    fake = FakeSdilej()

    def lost(*_args, **_kwargs):
        raise requests.ConnectionError("lost")

    accounts = SourceAccountPool(tmp_path, KEY, ACCOUNTS, login_function=lost,
                                 new_client=fake.client, clock=lambda: 1000.0)
    with pytest.raises(requests.ConnectionError):
        accounts.session()
    with pytest.raises(SourceCooldown):
        accounts.session()


def test_factory_requires_three_distinct_slots_and_a_key(tmp_path, monkeypatch):
    env = {f"SDILEJ_{slot}_EMAIL": email for slot, (email, _) in enumerate(ACCOUNTS, 1)}
    env |= {f"SDILEJ_{slot}_PASSWORD": password for slot, (_, password) in enumerate(ACCOUNTS, 1)}
    env["SDILEJ_SESSION_DIR"] = str(tmp_path)
    with pytest.raises(ValueError):
        source_session_factory({**env, "SDILEJ_SESSION_KEY": ""})
    two = {key: value for key, value in env.items() if not key.startswith("SDILEJ_3_")}
    with pytest.raises(ValueError):
        source_session_factory({**two, "SDILEJ_SESSION_KEY": KEY})
    duplicate = {**env, "SDILEJ_3_EMAIL": "ONE@example.test", "SDILEJ_SESSION_KEY": KEY}
    with pytest.raises(ValueError):
        source_session_factory(duplicate)
    assert callable(source_session_factory({**env, "SDILEJ_SESSION_KEY": KEY}))


def test_without_slots_the_single_account_login_stays(monkeypatch):
    calls = []
    monkeypatch.setattr(source_accounts, "login", lambda email, password: calls.append(email) or "s")
    opener = source_session_factory({"SDILEJ_EMAIL": "solo@example.test", "SDILEJ_PASSWORD": "x"})
    assert opener() == "s"
    assert calls == ["solo@example.test"]
