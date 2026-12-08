"""Screenshot an audit report HTML to a PNG in headless Chrome, with the network blocked.

    python scripts/shoot_report.py results/audit_demo.html results/audit_demo.png [--width 1100] [--height 2200]

Every request that is not a ``file:`` or ``data:`` URL is aborted and counted, so a report that reaches for the
network (a web font, a script) fails here instead of looking fine on a connected laptop. It also prints the font
families the report actually rendered with (from the DevTools protocol) so "renders in IBM Plex" is a measurement.
Needs ``playwright`` (``pip install playwright``) and a system Chrome; used by maintainers only, not a runtime dependency.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path


def shoot(html: Path, png: Path, width: int = 1100, height: int | None = None) -> dict:
    from playwright.sync_api import sync_playwright

    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    blocked: list[str] = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=chrome, headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": width, "height": 900})

        def gate(route):
            if route.request.url.startswith(("file:", "data:")):
                route.continue_()
            else:
                blocked.append(route.request.url)
                route.abort()

        page.route("**/*", gate)
        page.goto(html.resolve().as_uri())
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(300)
        cdp = page.context.new_cdp_session(page)
        cdp.send("DOM.enable")
        cdp.send("CSS.enable")
        root = cdp.send("DOM.getDocument")["root"]["nodeId"]
        fonts = set()
        for sel in ("body", "h1", ".eyebrow", ".tile .v", ".chart .tick"):
            nid = cdp.send("DOM.querySelector", {"nodeId": root, "selector": sel})["nodeId"]
            if nid:
                for f in cdp.send("CSS.getPlatformFontsForNode", {"nodeId": nid})["fonts"]:
                    fonts.add((sel, f["familyName"], f["isCustomFont"]))
        png.parent.mkdir(parents=True, exist_ok=True)
        if height:  # crop to the top `height` pixels of the page (header cards and the first sections)
            page.screenshot(path=str(png), clip={"x": 0, "y": 0, "width": width, "height": height}, full_page=True)
        else:
            page.screenshot(path=str(png), full_page=True)
        browser.close()
    return {"blocked_requests": blocked, "fonts": sorted(fonts)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("html")
    ap.add_argument("png")
    ap.add_argument("--width", type=int, default=1100)
    ap.add_argument("--height", type=int, help="crop to the top HEIGHT pixels instead of the full page")
    a = ap.parse_args()
    info = shoot(Path(a.html), Path(a.png), a.width, a.height)
    print("blocked network requests:", info["blocked_requests"] or "none")
    for sel, fam, custom in info["fonts"]:
        print(f"  {sel:12s} {fam} (custom web font: {custom})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
