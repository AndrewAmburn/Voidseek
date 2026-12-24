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
        data = "\n".join(atoms + ["TER"] + [r[:21] + "B" + r[22:] for r in atoms] + ["END", ""])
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
        else:
            assert response.value.status == 422 and "fetch" in response.value.json()["error"]
        check_local_uploads(page, example)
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
