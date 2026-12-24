"""Independent Chromium check. Run after installing playwright and its browser."""

import argparse
import csv
import json
import threading
from pathlib import Path

import torch
from playwright.sync_api import expect, sync_playwright

from partner_atlas import TASKS, Predictor
from partner_atlas.report import EXAMPLE
from partner_atlas.server import Viewer


def download(page, kind):
    page.locator("#save").click()
    with page.expect_download() as item:
        page.locator("#" + kind).click()
    return item.value.path()


def check_keyboard_selection(page):
    # Leave the pointer stationary above the table. As the selected row
    # scrolls into view, other rows will pass underneath the pointer.
    buttons = page.locator("#rows button")
    buttons.first.click()
    for key, target in [("End", buttons.last), ("Home", buttons.first)]:
        page.keyboard.press(key)
        expect(target).to_be_focused()
        expect(target).to_have_attribute("aria-current", "true")
        # Wait for scroll-driven boundary events before checking the preview.
        page.evaluate(
            "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
        )
        label = page.locator("#sequence").get_attribute("aria-valuetext")
        assert label.startswith(target.inner_text() + " ")
        assert page.locator("#selection").text_content().startswith(label + " ")

    # A real pointer movement should still preview a different residue.
    buttons.nth(1).hover()
    expect(page.locator("#selection")).to_contain_text(buttons.nth(1).inner_text())
    expect(buttons.first).to_have_attribute("aria-current", "true")
    page.mouse.move(0, 0)
    expect(page.locator("#selection")).to_contain_text(buttons.first.inner_text())


def check_local_uploads(page, example):
    # Reuse the offline report to exercise successful uploads without ESM-2.
    # Make Lys19 coincide with the gold Arg219 marker in every projection.
    example["residues"][18]["ca"] = example["residues"][218]["ca"]
    transport_names = []

    def predict(route):
        name = route.request.headers["x-filename"]
        transport_names.append(name)
        route.fulfill(json={**example, "name": name})

    page.route("**/api/predict?chain=A", predict)
    structure = (EXAMPLE / "Q7WY78.pdb").read_bytes()
    expect(page.locator("#save")).to_be_enabled()
    for name in ("run α.pdb", "run β.pdb", "=run, γ.pdb"):
        page.locator("#file").set_input_files(
            {"name": name, "mimeType": "application/octet-stream", "buffer": structure}
        )
        expect(page.locator("#protein")).to_have_text(name)
        assert json.loads(download(page, "json").read_text(encoding="utf-8"))["name"] == name
        with download(page, "csv").open(encoding="utf-8-sig", newline="") as stream:
            expected = "'" + name if name.startswith("=") else name
            assert {row["structure"] for row in csv.DictReader(stream)} == {expected}
    assert transport_names == ["run__.pdb", "run__.pdb", "_run___.pdb"]

    page.locator('#rows tr[data-index="18"] button').click()
    page.locator("#focus").click()
    page.evaluate("() => new Promise(requestAnimationFrame)")
    box = page.locator("#scene").bounding_box()
    x, y = box["x"] + box["width"] / 2 - 15, box["y"] + box["height"] / 2
    page.mouse.move(x, y)
    expect(page.locator("#selection")).to_contain_text("Lys 19")
    page.mouse.down()
    page.mouse.move(x + 2, y)
    page.mouse.up()
    expect(page.locator("#sequence")).to_have_attribute("aria-valuenow", "19")

    # The larger gold marker is exposed just beyond the selected marker.
    # Dragging from there rotates without changing the selection.
    page.mouse.move(x + 8, y)
    expect(page.locator("#selection")).to_contain_text("Arg 219")
    page.mouse.down()
    page.mouse.move(x + 35, y + 20)
    page.mouse.up()
    expect(page.locator("#sequence")).to_have_attribute("aria-valuenow", "19")
    # A small movement back into the overlap still selects the pressed marker.
    page.mouse.move(x + 8, y)
    page.mouse.down()
    page.mouse.move(x + 6, y)
    page.mouse.up()
    expect(page.locator("#sequence")).to_have_attribute("aria-valuenow", "219")


def check_offline_chain_recovery(page):
    """Run even without ESM-2. A rejected report must never enter the file cache."""
    chains = []
    for i, name in enumerate("ABC"):
        trace = [[p, p * 3.7, i * 15, p % 3] for p in range(1, 11 + i)]
        chains.append({"id": name, "length": len(trace), "trace": trace, "eligible": True})
    calls = []

    def overview(route):
        route.fulfill(json={"chains": chains})

    def predict(route):
        name = route.request.url.split("chain=")[1]
        i = "ABC".index(name)
        calls.append(name)
        # Vary one property per rejection and retry the same uncached chain.
        attempt = calls.count("A") if name == "A" else 0
        order = list(TASKS)
        if attempt == 1:
            order[0], order[1] = order[1], order[0]
        route.fulfill(
            json={
                "chain": name,
                "model": "changed" if attempt == 2 else "synthetic",
                "score_type": "probability" if attempt == 3 else "logit",
                "tasks": [{"id": t, "label": t} for t in order],
                "residues": [
                    {
                        "chain": name,
                        "num": p,
                        "position": p,
                        "aa": "G",
                        "ca": ca,
                        "scores": [1000 * i + 10 * p + TASKS.index(t) for t in order],
                    }
                    for p, *ca in chains[i]["trace"]
                ],
            }
        )

    # The prior response's headers can arrive before the UI releases its busy guard.
    expect(page.locator("#drop")).to_be_enabled()
    page.route("**/api/chains?context=1", overview)
    page.route("**/api/predict?*", predict)
    page.locator("#file").set_input_files(
        {"name": "synthetic.cif", "mimeType": "application/octet-stream", "buffer": b"fixture"}
    )
    expect(page.locator("#chainPicker")).to_be_visible()
    page.select_option("#whichChain", "B")
    page.locator('#chainPicker [value="analyze"]').click()
    expect(page.locator("#protein")).to_have_text("synthetic.cif")
    active = page.locator("#activeChain")
    count = page.locator("#scoredCount")
    run = page.locator("#runRemaining")
    previous = page.locator("#selection").inner_text()
    for attempt in range(1, 4):
        if attempt == 1:
            run.click()
        else:
            active.select_option("A")
        expect(page.locator("#error")).to_contain_text("Model or task order changed")
        expect(active).to_be_enabled()
        expect(active).to_have_value("B")
        expect(count).to_have_text("1 of 3 scored")
        expect(page.locator("#selection")).to_have_text(previous)
        assert calls == ["B"] + ["A"] * attempt

    # Request a stop as soon as the click handler reaches the first fetch.
    # This works with an immediate mock response, without a timing sleep.
    run.evaluate(
        """button => button.addEventListener('click', () => {
            document.getElementById('stopBatch').click();
        }, {once: true})"""
    )
    run.click()
    expect(count).to_have_text("2 of 3 scored")
    expect(active).to_be_enabled()
    expect(page.locator("#error")).to_be_hidden()
    assert calls == ["B"] + ["A"] * 4
    run.click()
    expect(count).to_have_text("3 of 3 scored")
    expect(active).to_have_value("B")
    assert calls == ["B"] + ["A"] * 4 + ["C"]
    page.locator("#save").click()
    page.select_option("#exportScope", "all")
    with page.expect_download() as item:
        page.locator("#csv").click()
    with item.value.path().open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    # Export in file order despite scoring B first. Check each value by ID.
    assert [(r["chain"], int(r["number"]), [int(r[t]) for t in TASKS]) for r in rows] == [
        (c["id"], p, [1000 * i + 10 * p + k for k in range(len(TASKS))])
        for i, c in enumerate(chains)
        for p in range(1, c["length"] + 1)
    ]
    page.unroute("**/api/chains?context=1", overview)
    page.unroute("**/api/predict?*", predict)


def check_chain_tools(page, options):
    expect(page.locator("#chainBar")).to_be_visible()
    expect(page.locator("#activeChain")).to_have_value("B")
    expect(page.locator("#scoredCount")).to_have_text("1 of 2 scored")
    expect(page.locator("#context")).to_be_checked()
    page.locator('[data-task="protein"]').click()
    before = page.locator("#selection").inner_text()
    page.wait_for_timeout(250)
    if options.capture:
        page.screenshot(path=str(options.capture.with_name("multichain.png")), full_page=True)
    scene = page.locator("#scene")
    first = scene.screenshot()
    page.locator("#context").uncheck()
    page.wait_for_timeout(100)
    assert scene.screenshot() != first
    expect(page.locator("#selection")).to_have_text(before)
    page.locator("#context").check()
    with page.expect_response(lambda r: "/api/predict?chain=A" in r.url, timeout=90000) as res:
        page.locator("#runRemaining").click()
    assert res.value.ok
    expect(page.locator("#scoredCount")).to_have_text("2 of 2 scored")
    expect(page.locator("#runRemaining")).to_be_hidden()
    expect(page.locator("#activeChain")).to_have_value("B")
    # Silently issuing another prediction would discard the per-file cache.
    calls = []

    def reject(route):
        calls.append(route.request.url)
        route.abort()

    page.route("**/api/predict?*", reject)
    for chain in ("A", "B", "A"):
        page.select_option("#activeChain", chain)
        expect(page.locator("#chain")).to_have_text("Chain " + chain)
        expect(page.locator('[data-task="protein"]')).to_have_attribute("aria-pressed", "true")
    assert not calls
    page.unroute("**/api/predict?*", reject)
    for fmt in ("json", "csv"):
        page.locator("#save").click()
        expect(page.locator("#exportScope")).to_have_value("one")
        page.select_option("#exportScope", "all")
        with page.expect_download() as item:
            page.locator("#" + fmt).click()
        with item.value.path().open(encoding="utf-8-sig") as stream:
            if fmt == "csv":
                assert [r["chain"] for r in csv.DictReader(stream)] == ["A"] * 322 + ["B"] * 322
            else:
                reports = json.load(stream)
                assert [r["chain"] for r in reports] == ["A", "B"]
                assert all(all(r["chain"] == c["chain"] for r in c["residues"]) for c in reports)
    assert json.loads(download(page, "json").read_text())["chain"] == "A"
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator("#activeChain")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.set_viewport_size({"width": 1440, "height": 970})


def check_batch_upload(page, data, original_b, options):
    """A partial batch must preserve the previous file. A retry starts with clean state."""

    def upload():
        expect(page.locator("#drop")).to_be_enabled()
        page.locator("#file").set_input_files(
            {"name": "batch.pdb", "mimeType": "application/octet-stream", "buffer": data.encode()}
        )
        expect(page.locator("#chainPicker")).to_be_visible()
        expect(page.locator("#batchAll")).to_be_visible()
        expect(page.locator("#batchAll")).not_to_be_checked()
        page.select_option("#whichChain", "B")
        page.locator("#batchAll").check()
        assert page.evaluate(
            "document.getElementById('chainPicker').scrollWidth <= document.getElementById('chainPicker').clientWidth"
        )
        if options.capture:
            page.screenshot(path=str(options.capture.with_name("chain-picker.png")))
        page.locator('#chainPicker [value="analyze"]').click()

    previous = page.locator("#protein").inner_text()
    page.set_viewport_size({"width": 390, "height": 844})

    def partial(route):
        route.fulfill(json={"reports": []})

    page.route("**/api/score-all", partial)
    upload()
    expect(page.locator("#error")).to_contain_text("Incomplete batch")
    expect(page.locator("#protein")).to_have_text(previous)
    page.unroute("**/api/score-all", partial)
    with page.expect_response(
        lambda r: r.url.endswith("/api/score-all"), timeout=90000
    ) as response:
        upload()
    if options.esm_path:
        assert response.value.ok, response.value.text()
        a, b = response.value.json()["reports"]
        assert a["chain"] == "A" and b["chain"] == "B"
        assert b["residues"] == original_b["residues"]
        expect(page.locator("#activeChain")).to_have_value("B")
        expect(page.locator("#scoredCount")).to_have_text("2 of 2 scored")
        expect(page.locator("#protein")).to_have_text("batch.pdb")
        assert json.loads(download(page, "json").read_text())["residues"] == b["residues"]
    else:
        assert response.value.status == 422
        expect(page.locator("#protein")).to_have_text(previous)
    page.set_viewport_size({"width": 1440, "height": 970})


def exercise(server, options):
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 970}, accept_downloads=True)
        errors, unexpected = [], []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request",
            lambda r: (
                unexpected.append(r.url)
                if not r.url.startswith((server.origin + "/", "blob:", "data:"))
                else None
            ),
        )
        page.goto(server.origin, wait_until="networkidle")
        page.locator("#rows tr").first.wait_for(timeout=30000)
        expect(page.locator("#tasks button")).to_have_count(8)
        page.evaluate("document.fonts.ready")
        if options.capture:
            page.wait_for_timeout(800)
            page.screenshot(path=str(options.capture), full_page=True)
        check_keyboard_selection(page)
        for task in TASKS:
            button = page.locator(f'#tasks button[data-task="{task}"]')
            button.click()
            expect(button).to_have_attribute("aria-pressed", "true")
        page.locator("#search").fill("322")
        expect(page.locator("#rows tr").first).to_be_visible()
        page.locator("#search").fill("")
        page.locator("#rows tr").first.click()
        with download(page, "csv").open(encoding="utf-8-sig") as stream:
            table = list(csv.reader(stream))
        assert len(table) == 323 and table[0][-8:] == list(TASKS)
        example = json.loads(download(page, "json").read_text(encoding="utf-8"))
        assert len(example["residues"]) == 322
        assert download(page, "png").read_bytes()[:4] == b"\x89PNG"
        page.locator("#file").set_input_files(
            {"name": "bad.cif", "mimeType": "application/octet-stream", "buffer": b"bad"}
        )
        expect(page.locator("#error")).to_be_visible()
        expect(page.locator("#rows tr").first).to_be_visible()
        atoms = [
            r for r in (EXAMPLE / "Q7WY78.pdb").read_text().splitlines() if r.startswith("ATOM")
        ]
        data = "\n".join(
            atoms
            + ["TER"]
            + [r[:21] + "B" + r[22:30] + f"{float(r[30:38]) + 55:8.3f}" + r[38:] for r in atoms]
            + ["END", ""]
        )
        page.locator("#file").set_input_files(
            {"name": "two.pdb", "mimeType": "application/octet-stream", "buffer": data.encode()}
        )
        expect(page.locator("#chainPicker")).to_be_visible()
        page.select_option("#whichChain", "B")
        with page.expect_response(
            lambda r: "/api/predict?chain=B" in r.url, timeout=90000
        ) as response:
            page.locator('#chainPicker [value="analyze"]').click()
        if options.esm_path:
            assert response.value.ok, response.value.text()
            result = response.value.json()
            assert result["chain"] == "B" and len(result["residues"]) == 322
            check_chain_tools(page, options)
        else:
            assert response.value.status == 422 and "fetch" in response.value.json()["error"]
        check_batch_upload(page, data, response.value.json(), options)
        check_offline_chain_recovery(page)
        check_local_uploads(page, example)
        expect(page.locator("#chainBar")).to_be_hidden()
        page.set_viewport_size({"width": 390, "height": 844})
        expect(page.locator("#taskSelect")).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        browser.close()
        assert not errors, errors
        assert not unexpected, unexpected


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--capture", type=Path)
    cli.add_argument("--esm-path", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    model = Predictor("cpu", esm_path=args.esm_path or Path("deliberately-absent/esm.safetensors"))
    with Viewer(model) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            exercise(server, args)
        finally:
            server.shutdown()
            worker.join()
    print("Browser checks passed")


if __name__ == "__main__":
    main()
