"""End-to-end regression test for the locally served demonstration. Run from repo root."""

import csv
from io import StringIO
from pathlib import Path
import subprocess
import sys

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def check_explorer(browser, url):
    page = browser.new_page(viewport={"width": 1200, "height": 840})
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    expect(page.locator("#meta")).to_contain_text("137 tokens", timeout=15000)
    page.get_by_role("button", name="Trace Figure 1").click()
    panel = page.get_by_role("dialog")
    expect(panel.get_by_role("heading", name="Token 56", exact=True)).to_be_visible()
    expect(panel.locator("#leftItems button")).to_have_count(16)
    expect(panel.locator("#leftItems .example")).to_contain_text("Val160")
    panel.locator("#rightItems .example").click()
    expect(panel).not_to_be_visible()
    expect(page.locator("#coords")).to_contain_text("Ile272")
    page.locator("#edges").click()
    expect(panel.locator("#rightItems button")).to_have_count(10)
    panel.get_by_role("button", name="Close neighborhoods").click()
    page.locator("#compare").check()
    expect(page.locator("#list .selected")).to_contain_text("Ile272")
    with page.expect_download() as item:
        page.locator("#save").click()
    rows = list(csv.DictReader(StringIO(item.value.path().read_text())))
    assert len(rows) == 322 and rows[0]["residue"] == "78"
    top = next(r for r in rows if r["residue"] == "235")
    assert top["rank"] == "2" and top["static_rank"] == "7"

    page.set_viewport_size({"width": 390, "height": 844})
    page.locator("#clear").click()
    page.locator("#examplePath").click()
    page.keyboard.press("Escape")
    page.locator("#inspect").click()
    expect(page.locator("#wallName")).to_contain_text("24 nearest heavy atoms")
    page.locator("#inspect").click()
    page.locator("#file").set_input_files(ROOT / "examples" / "Q7WY78.pdb")
    expect(page.locator("#source")).to_have_text("PREDICTED STRUCTURE", timeout=15000)
    expect(page.locator("#examplePath")).to_be_hidden()
    page.locator("#file").set_input_files(
        dict(name="broken.pdb", mimeType="text/plain", buffer=b"END\n")
    )
    expect(page.get_by_role("alert")).to_contain_text("Previous result retained")
    expect(page.locator("#meta")).to_contain_text("322 residues")
    assert not errors, errors
    page.close()


if __name__ == "__main__":
    with subprocess.Popen(
        [sys.executable, "-u", "viewer.py", "--no-browser", "--port", "0"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
    ) as server:
        try:
            url = server.stdout.readline().split()[4]
            assert url.startswith("http://127.0.0.1:")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                check_explorer(browser, url)
                browser.close()
        finally:
            server.terminate()
    print("PASS demo graph, CSV, upload, errors, mobile wall inspection")
