"""Keep the one-file demo and local frontend in sync."""
import hashlib
from html import unescape
from pathlib import Path
import re
from urllib.parse import unquote
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def test_saved_results_integrity():
    page = (ROOT / "public-demo/index.html").read_bytes()
    workflow = (ROOT / ".github/workflows/pages.yml").read_text(encoding="utf-8")
    assert hashlib.sha256(page).hexdigest() + "  index.html" in workflow
    assert b"Saved-results demo" in page


def test_titles_and_favicon():
    local = (ROOT / "frontend/index.html").read_text(encoding="utf-8")
    demo = (ROOT / "public-demo/index.html").read_text(encoding="utf-8")
    for page in (local, demo):
        assert "<title>EchoSpoor – Multimodal Biodiversity Discovery, Open-Set Species Recognition & Ecological Intelligence</title>" in unescape(page)
    assert 'href="/echospoor.svg"' in local
    svg = (ROOT / "frontend/public/echospoor.svg").read_text(encoding="utf-8")
    embedded = unquote(re.search(r'href="data:image/svg\+xml,([^"]+)"', demo)[1])
    assert ElementTree.fromstring(embedded).tag == "{http://www.w3.org/2000/svg}svg"
    assert embedded == "".join(line.strip() for line in svg.splitlines())
