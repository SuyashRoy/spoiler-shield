"""Frontend serving tests: "/" returns the page with its CSP header, the static
files are served, and the page has no inline script or HTML sink in app.js.
No Firestore, no NIM, no .env (lifespan doesn't run without `with TestClient`)."""

import re

from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_index_is_html_with_csp():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<title>Spoiler Shield</title>" in r.text
    csp = r.headers["content-security-policy"]
    assert "default-src 'self'" in csp and "script-src 'self'" in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert r.headers["x-content-type-options"] == "nosniff"


def test_static_files_are_served():
    for path, kind in [("/static/app.js", "javascript"), ("/static/style.css", "text/css")]:
        r = client.get(path)
        assert r.status_code == 200 and kind in r.headers["content-type"], path


def test_index_has_no_inline_script_style_or_cdn():
    html = client.get("/").text
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.S)
    assert scripts and all('src="/static/' in attrs and not body.strip() for attrs, body in scripts)
    assert "style=" not in html and "<style" not in html
    assert not re.search(r"""(src|href)=["']https?://""", html)  # all assets local


def test_app_js_has_no_html_sinks():
    # GUARDRAIL: server text is rendered with textContent only.
    js = client.get("/static/app.js").text
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in js, sink
