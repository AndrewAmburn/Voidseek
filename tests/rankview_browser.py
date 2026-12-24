"""Offline selected-residue interactions. Run with python tests/rankview_browser.py."""

import json
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright

from partner_atlas.report import LABELS, TASKS
from partner_atlas.server import ASSETS, STATIC


def sample(chain, size):
    """The first two residues tie in the protein column only."""
    return {
        "name": "example.pdb",
        "chain": chain,
        "model": "synthetic",
        "score_type": "logit",
        "tasks": [{"id": t, "label": LABELS[t]} for t in TASKS],
        "residues": [
            {
                "chain": chain,
                "aa": "R",
                "num": 100 + i,
                "icode": "A" if i == 2 else "",
                "position": i + 1,
                "ca": [3.5 * i, i % 3, i % 2],
                "scores": [-max(1, i), i, -i, i, -i, i, -i, i],
            }
            for i in range(size)
        ],
    }


def check_guide(page):
    for width, height in [(1366, 768), (390, 844)]:
        page.set_viewport_size({"width": width, "height": height})
        for _ in range(2):
            page.locator("#help").click()
            expect(page.locator("#guideTitle")).to_be_focused()
            expect(page.locator("#guide p").first).to_be_in_viewport()
            assert page.locator("#guide").evaluate("node => node.scrollTop") == 0
            page.locator("#guide button").click()
            expect(page.locator("#help")).to_be_focused()
    page.set_viewport_size({"width": 1440, "height": 970})


def check_export_notes(page):
    # The active chain is clean. The other scored chain has a warning.
    expect(page.locator("#chainWarnings")).to_have_text("Input notes for B")
    expect(page.locator("#warnings")).to_be_hidden()
    page.locator("#save").click()
    expect(page.locator("#exportWarnings")).to_be_hidden()
    page.select_option("#exportScope", "all")
    expect(page.locator("#warningList li")).to_have_text(["Chain B · Only Cα atoms are present."])
    expect(page.locator("#exportNote")).to_contain_text("CSV omits them")
    assert page.locator("#downloads").evaluate("d => d.scrollWidth <= d.clientWidth")
    page.select_option("#exportScope", "one")
    expect(page.locator("#exportWarnings")).to_be_hidden()
    page.select_option("#exportScope", "all")
    with page.expect_download() as item:
        page.locator("#json").click()
    reports = json.loads(item.value.path().read_text())
    assert [r["chain"] for r in reports] == ["A", "B"]
    assert reports[1]["warnings"] == ["Only Cα atoms are present."]


def exercise(page):
    a, b = sample("A", 12), sample("B", 18)
    for r in a["residues"][2:]:
        r["position"] += 1
    b["warnings"] = ["Only Cα atoms are present."]
    overview = {
        "chains": [
            {"id": "A", "length": 12, "position_source": "deposited"},
            {"id": "B", "length": 18, "position_source": "observed"},
        ]
    }

    def respond(route):
        path = urlsplit(route.request.url).path
        if path in ASSETS:
            name, mime = ASSETS[path]
            route.fulfill(body=(STATIC / name).read_bytes(), content_type=mime + "; charset=utf-8")
        elif path == "/api/example":
            route.fulfill(json=a)
        elif path == "/api/chains":
            route.fulfill(json=overview)
        elif path == "/api/predict":
            route.fulfill(json=b if route.request.url.endswith("chain=B") else a)
        elif path == "/api/score-all":
            route.fulfill(json={"reports": [a, b]})
        else:
            route.abort()

    page.route("**/*", respond)
    page.goto("https://atlas.invalid/")
    profile = page.locator("#partnerRanks")
    buttons = profile.locator("button")
    title = page.locator("#rankResidue")
    expect(buttons).to_have_count(8)
    check_guide(page)
    expect(title).to_have_text("Arg 111 · Chain A")
    page.locator("#sequence").press("Home")
    page.locator("#sequence").press("ArrowRight")
    expect(buttons.first).to_have_accessible_name("Protein, Arg 101, rank 1 of 12")
    page.locator("#sequence").press("ArrowRight")
    expect(title).to_have_text("Arg 102A · Chain A")
    expect(page.locator("#rankPosition")).to_have_text("Sequence position 4 · Observed 3 of 12")
    expect(page.locator("#sequence")).to_have_accessible_description(
        "Sequence position 4 · Observed 3 of 12"
    )
    expect(profile.locator("strong")).to_have_text(["#3", "#10"] * 4)

    # Table filters and pointer previews must not change the pinned residue.
    page.locator("#rows tr").first.hover()
    expect(title).to_have_text("Arg 102A · Chain A")
    page.locator("#search").fill("111")
    expect(buttons.first).to_have_accessible_name("Protein, Arg 102A, rank 3 of 12")
    buttons.first.press("Enter")
    expect(buttons.first).to_be_focused()
    expect(buttons.first).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#rows tr.active button")).to_have_text("Arg 102A")
    expect(page.locator("#taskSelect")).to_have_value("0")
    expect(page.locator("#sequence")).to_have_attribute("aria-valuenow", "3")
    page.locator("#tasks button").nth(1).click()
    expect(title).to_have_text("Arg 111 · Chain A")

    for width in (1281, 1050, 851, 744, 390, 320):
        page.set_viewport_size({"width": width, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert buttons.evaluate_all("items => items.every(b => b.scrollWidth <= b.clientWidth)")
    page.locator("#file").set_input_files(
        {"name": "sample.pdb", "mimeType": "application/octet-stream", "buffer": b"synthetic"}
    )
    page.locator('#chainPicker [value="analyze"]').click()
    expect(page.locator("#activeChain")).to_be_visible()
    expect(page.locator("#rankPosition")).to_have_text("Deposited position 13 · Observed 12 of 12")
    page.locator("#runRemaining").click()
    expect(page.locator("#scoredCount")).to_have_text("2 of 2 scored")
    check_export_notes(page)
    page.select_option("#activeChain", "B")
    expect(title).to_have_text("Arg 117 · Chain B")
    expect(page.locator("#rankPosition")).to_have_text("Observed 18 of 18")
    expect(page.locator("#warnings")).to_have_text("Only Cα atoms are present.")
    expect(page.locator("#rankScope")).to_have_text("Rank among 18 residues")
    buttons.first.click()
    expect(title).to_have_text("Arg 117 · Chain B")
    expect(buttons.first).to_have_accessible_name("Protein, Arg 117, rank 18 of 18")
    page.select_option("#taskSelect", "2")
    expect(title).to_have_text("Arg 100 · Chain B")

    overview["can_batch"] = True
    page.locator("#file").set_input_files(
        {"name": "batch.pdb", "mimeType": "chemical/x-pdb", "buffer": b"synthetic"}
    )
    page.locator("#batchAll").check()
    page.locator('#chainPicker [value="analyze"]').click()
    expect(page.locator("#protein")).to_have_text("batch.pdb")
    check_export_notes(page)

    # A short peptide is visible but never becomes a scoring target.
    overview["can_batch"] = False
    overview["chains"] = [
        {"id": "A", "length": 12, "trace": [[r["position"], *r["ca"]] for r in a["residues"]]}
    ]
    overview["context_only"] = [
        {"id": "P", "length": 6, "atoms": 29, "trace": [[i + 1, i * 3.5, 5, 4] for i in range(6)]}
    ]
    overview["minimum"] = {"residues": 10, "atoms": 25}
    page.locator("#file").set_input_files(
        {"name": "short.pdb", "mimeType": "chemical/x-pdb", "buffer": b"fixture"}
    )
    expect(page.locator("#warnings")).to_contain_text("Unscored chain P (6 residues)")
    expect(page.locator("#chainWarnings")).to_be_hidden()
    expect(page.locator("#context")).to_be_visible()
    expect(page.locator("#scoredCount")).to_have_text("1 of 1 scored")
    expect(page.locator("#activeChain option").last).to_be_disabled()
    expect(page.locator("#runRemaining")).to_be_hidden()
    page.locator("#context").uncheck()
    expect(page.locator("#rankScope")).to_have_text("Rank among 12 residues")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            exercise(browser.new_page(viewport={"width": 1440, "height": 970}))
        finally:
            browser.close()
    print("Selected-residue rank checks passed")
