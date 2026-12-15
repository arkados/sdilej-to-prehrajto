import pytest
import requests

from sdilej_to_prehrajto import session_pool
from sdilej_to_prehrajto.session_pool import AllAccountsCoolingDown, SessionPool, accounts_from_env
from sdilej_to_prehrajto.sdilej import SdilejError


def fake_login(calls):
    def login(email, password):
        calls.append(email)
        session = requests.Session()
        session.cookies.set("SDILEJ", "s-" + email, domain="sdilej.cz", path="/")
        return session
    return login


@pytest.fixture(autouse=True)
def valid_probe(monkeypatch):
    def get(self, url, **kwargs):
        response = requests.Response()
        response.status_code = 200 if "SDILEJ" in self.cookies else 302
        return response
    monkeypatch.setattr(requests.Session, "get", get)


def test_each_account_logs_in_once_and_sessions_rotate(tmp_path):
    calls = []
    pool = SessionPool(tmp_path, [("a@x.cz", "p"), ("b@x.cz", "p"), ("c@x.cz", "p")],
                       login_func=fake_login(calls))
    used = [pool.session().cookies.get("SDILEJ") for _ in range(9)]
    assert sorted(calls) == ["a@x.cz", "b@x.cz", "c@x.cz"]
    assert used[:3] == ["s-a@x.cz", "s-b@x.cz", "s-c@x.cz"] and used[3:6] == used[:3]


def test_second_process_reuses_saved_login(tmp_path):
    calls = []
    SessionPool(tmp_path, [("a@x.cz", "p")], login_func=fake_login(calls)).session()
    SessionPool(tmp_path, [("a@x.cz", "p")], login_func=fake_login(calls)).session()
    assert calls == ["a@x.cz"]


def test_failed_login_fences_account_and_next_account_is_used(tmp_path):
    def login(email, password):
        if email == "a@x.cz":
            raise SdilejError("429")
        return fake_login([])(email, password)
    pool = SessionPool(tmp_path, [("a@x.cz", "p"), ("b@x.cz", "p")], login_func=login)
    with pytest.raises(SdilejError):
        pool.session()
    assert pool.session().cookies.get("SDILEJ") == "s-b@x.cz"
    attempts = []
    other = SessionPool(tmp_path, [("a@x.cz", "p")], login_func=lambda *a: attempts.append(a))
    with pytest.raises(AllAccountsCoolingDown):
        other.session()
    assert attempts == []


def test_accounts_from_env_rejects_duplicates_and_half_pairs():
    env = {"SDILEJ_EMAIL": "a@x.cz", "SDILEJ_PASSWORD": "p",
           "SDILEJ_2_EMAIL": "A@x.cz", "SDILEJ_2_PASSWORD": "p"}
    with pytest.raises(SdilejError):
        accounts_from_env(env)
    with pytest.raises(SdilejError):
        accounts_from_env({"SDILEJ_EMAIL": "a@x.cz"})
    env["SDILEJ_2_EMAIL"] = "b@x.cz"
    assert [e for e, _ in accounts_from_env(env)] == ["a@x.cz", "b@x.cz"]
