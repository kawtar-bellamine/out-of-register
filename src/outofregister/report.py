"""Pour the results into one self-contained page: no server, no external file."""
from __future__ import annotations

import base64
from pathlib import Path

WEB = Path(__file__).parent / "web"


def write(page_json: Path, dest: Path, repo: str) -> Path:
    font = base64.b64encode((WEB / "archivo.woff2").read_bytes()).decode()
    data = page_json.read_text().replace("</", "<\\/")
    if "NaN" in data:
        raise ValueError("the results contain NaN, which a browser cannot read")
    html = (WEB / "page.html").read_text(encoding="utf8").replace("__FONT__", font).replace("__REPO__", repo).replace("__DATA__", data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf8")
    return dest
