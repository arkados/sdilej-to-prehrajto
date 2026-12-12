import pytest
import requests

from sdilej_to_prehrajto.sdilej import login


@pytest.mark.parametrize("enabled", [False, True])
def test_sdilej_website_can_use_ipv6_without_rerouting_media(monkeypatch, enabled):
    monkeypatch.setenv("SDILEJ_WEB_IPV6", str(int(enabled)))
    with requests.Session() as session:
        default = session.get_adapter("https://sdilej.cz/prihlasit")
        response = requests.Response()
        response.status_code = 200

        def get(url, **kwargs):
            adapter = session.get_adapter(url)
            assert adapter.poolmanager.connection_pool_kw.get("source_address") == (
                ("::", 0) if enabled else None
            )
            return response

        def post(url, **kwargs):
            session.cookies.set("SDILEJ", "mock-session")
            return get(url, **kwargs)

        monkeypatch.setattr(session, "get", get)
        monkeypatch.setattr(session, "post", post)
        assert login("user@example.test", "mock-password", session=session) is session
        get("https://www.sdilej.cz/nastaveni")

        for url in (
            "https://data7.sdilej.cz/files/video",
            "https://stream1.sdilej.cz/sdilej_profi.php",
            "https://sdilej.cz.example.test/",
            "https://prehraj.to/",
        ):
            assert session.get_adapter(url) is default
