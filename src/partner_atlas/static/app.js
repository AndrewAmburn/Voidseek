import {StructureView} from "./scene.js";

const el = id => document.getElementById(id);
const aminoAcids = Object.fromEntries(
  [..."ARNDCQEGHILKMFPSTWYVX"].map((letter, i) => [
    letter, "Ala Arg Asn Asp Cys Gln Glu Gly His Ile Leu Lys Met Phe Pro Ser Thr Trp Tyr Val Unk".split(" ")[i],
  ]),
);
const partnerIds = new Set([
  "protein", "small_molecule", "cofactor", "metal", "peptide", "nucleic_acid", "carbohydrate", "water_bridge",
]);
const view = new StructureView(el("scene"), el("sequence"), select, hover);
const table = el("rows");
let result = null, currentTask = 0, selected = 0, hovered = null;
let entries = [], rows = [], sort = "rank", descending = false, busy = false;

function message(id, text = "") {
  el(id).textContent = text;
  el(id).hidden = !text;
}

function textNode(tag, content) {
  const node = document.createElement(tag);
  node.textContent = content;
  return node;
}

function validate(data) {
  const finiteVector = (v, n) => Array.isArray(v) && v.length === n && v.every(Number.isFinite);
  if (!Array.isArray(data?.tasks) || data.tasks.length !== partnerIds.size ||
      !data.tasks.every(t => partnerIds.has(t.id) && typeof t.label === "string") ||
      new Set(data.tasks.map(t => t.id)).size !== partnerIds.size ||
      !Array.isArray(data.residues) || !data.residues.length ||
      !data.residues.every(r => finiteVector(r.ca, 3) && finiteVector(r.scores, data.tasks.length)
        && Number.isInteger(r.num) && Number.isInteger(r.position) && typeof r.aa === "string")) {
    throw new Error("The server returned an incomplete prediction. Please check the server version.");
  }
}

function taskButtons() {
  const options = [], buttons = [];
  for (const [i, task] of result.tasks.entries()) {
    const button = document.createElement("button");
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(icon.namespaceURI, "use");
    use.setAttribute("href", "#i-" + task.id);
    icon.setAttribute("aria-hidden", "true");
    icon.append(use);
    button.dataset.task = task.id;
    button.append(icon, task.label);
    button.addEventListener("click", () => switchTask(i));
    buttons.push(button);
    options.push(new Option(task.label, i));
  }
  el("tasks").replaceChildren(...buttons);
  el("taskSelect").replaceChildren(...options);
}

function traceColor(strength) {
  const low = [82, 105, 137], mid = [132, 176, 202], high = [82, 229, 200];
  const start = strength < .7 ? low : mid, stop = strength < .7 ? mid : high;
  const t = strength < .7 ? strength / .7 : (strength - .7) / .3;
  const rgb = start.map((x, i) => Math.round(x + (stop[i] - x) * t));
  return "rgb(" + rgb.join(",") + ")";
}

function residueName(residue) {
  return (aminoAcids[residue.aa] || residue.aa) + " " + residue.num + (residue.icode || "");
}

function rankEntries() {
  const indices = result.residues.map((_, i) => i);
  const score = i => result.residues[i].scores[currentTask];
  indices.sort((a, b) => score(b) - score(a));
  const ranks = [];
  for (const [position, i] of indices.entries()) {
    const prior = indices[position - 1];
    ranks[i] = position && score(i) === score(prior) ? ranks[prior] : position + 1;
  }
  entries = result.residues.map((r, i) => {
    const name = residueName(r);
    const strength = 1 - (ranks[i] - 1) / Math.max(1, indices.length - 1);
    return {
      i, name, score: score(i), rank: ranks[i],
      barWidth: 1 - Math.log(ranks[i]) / Math.log(Math.max(2, indices.length)),
      trace: traceColor(strength), note: name + "  ·  #" + ranks[i],
      lookup: [r.aa, name.replace(/ /g, ""), r.aa + r.num + (r.icode || ""), String(r.num) + (r.icode || "")]
        .map(s => s.toLowerCase()),
    };
  });
  selected = indices[0];
  hovered = null;
}

function updateHighlights() {
  const cutoff = Number(el("highlights").value);
  for (const entry of entries) {
    entry.top = entry.rank <= cutoff;
    entry.color = entry.top ? "#ffd484" : entry.trace;
  }
  message("legendTop", cutoff ? "Top " + cutoff : "");
  view.setRanking(entries);
  renderRows();
}

// The ranking stays fixed when filtering the table. Ties share a rank.
function renderRows() {
  const query = el("search").value.trim().toLowerCase().replace(/\s/g, "");
  const visible = entries.filter(e => /^[a-z]$/.test(query)
    ? e.lookup[0] === query : e.lookup.some(s => s.startsWith(query)));
  const field = sort === "residue" ? "i" : sort;
  visible.sort((a, b) => (descending ? -1 : 1) * (a[field] - b[field]) || a.i - b.i);
  for (const field of ["rank", "residue", "score"]) {
    const header = el(field + "Sort").parentElement;
    if (sort === field) header.setAttribute("aria-sort", descending ? "descending" : "ascending");
    else header.removeAttribute("aria-sort");
  }

  const body = document.createDocumentFragment();
  rows = [];
  for (const e of visible) {
    const row = document.createElement("tr");
    rows[e.i] = row;
    row.dataset.index = e.i;
    const button = textNode("button", e.name);
    button.tabIndex = -1;
    button.setAttribute("aria-label", "Select " + e.name + ", rank " + e.rank);
    const cell = row.insertCell();
    cell.textContent = e.rank;
    row.insertCell().append(button);
    const track = document.createElement("div"), bar = document.createElement("i");
    track.className = "bar";
    track.setAttribute("aria-hidden", "true");
    bar.style.backgroundColor = e.color;
    bar.style.transform = "scaleX(" + e.barWidth + ")";
    track.append(bar);
    row.insertCell().append(track);
    const score = row.insertCell();
    score.textContent = e.score.toFixed(4);
    score.title = String(e.score);
    body.append(row);
  }
  table.replaceChildren(body);
  if (visible.length && !rows[selected]) table.querySelector("button").tabIndex = 0;
  el("scroll").scrollTop = 0;
  el("empty").hidden = visible.length > 0;
  el("matches").textContent = visible.length + " of " + entries.length + " residues";
  markSelection();
}

function markSelection() {
  const row = rows[selected];
  if (row) {
    row.classList.add("active");
    row.querySelector("button").tabIndex = 0;
    row.querySelector("button").setAttribute("aria-current", "true");
  }
  rows[hovered]?.classList.add("hover");
  const cursor = entries[hovered ?? selected];
  el("selection").textContent = cursor.note + "  ·  " + cursor.score.toFixed(4);
  el("sequence").setAttribute("aria-valuenow", selected + 1);
  el("sequence").setAttribute("aria-valuetext", entries[selected].note);
  view.setSelection(selected, hovered);
}

function select(index) {
  const prior = table.querySelector('button[tabindex="0"]');
  if (prior) prior.tabIndex = -1;
  rows[selected]?.classList.remove("active");
  rows[selected]?.querySelector("button").removeAttribute("aria-current");
  rows[hovered]?.classList.remove("hover");
  hovered = null;
  selected = index;
  if (!rows[index]) {
    el("search").value = "";
    renderRows();
  } else markSelection();
  // Scroll the score pane alone so a selection never moves the whole page.
  const pane = el("scroll"), row = rows[index].getBoundingClientRect();
  const rect = pane.getBoundingClientRect();
  const headerHeight = pane.querySelector("thead").offsetHeight;
  if (row.top < rect.top + headerHeight || row.bottom > rect.bottom) {
    pane.scrollTop += row.top - rect.top - (rect.height - row.height + headerHeight) / 2;
  }
}

function hover(index) {
  if (!result || hovered === index) return;
  rows[hovered]?.classList.remove("hover");
  hovered = index;
  markSelection();
}

function switchTask(index) {
  currentTask = index;
  for (const [i, button] of [...el("tasks").children].entries()) {
    button.setAttribute("aria-pressed", String(i === index));
  }
  el("taskSelect").value = index;
  el("scene").setAttribute("aria-label", result.tasks[index].label + " contact ranks on a C alpha trace");
  el("search").value = "";
  sort = "rank";
  descending = false;
  rankEntries();
  updateHighlights();
}

function show(data, example) {
  validate(data);
  result = data;
  const rs = data.residues;
  el("origin").textContent = example ? "Bundled example" : "Local file";
  el("protein").textContent = el("protein").title = data.name;
  el("chain").textContent = "Chain " + (data.chain || "(blank)");
  el("count").textContent = rs.length + " residues";
  el("first").textContent = residueName(rs[0]);
  el("last").textContent = residueName(rs[rs.length - 1]);
  el("sequence").setAttribute("aria-valuemax", rs.length);
  for (const option of el("highlights").options) option.disabled = Number(option.value) > rs.length;
  if (Number(el("highlights").value) > rs.length) el("highlights").value = "10";
  el("model").textContent = "Model · " + data.model;
  message("warnings", (data.warnings || []).join(" "));
  el("results").hidden = false;
  view.setStructure(rs);
  taskButtons();
  switchTask(data.tasks.findIndex(t => t.id === "small_molecule"));
}

async function request(path, file) {
  const options = {cache: "no-store", credentials: "omit"};
  if (file) {
    const filename = file.name.replace(/[^a-z0-9._-]/gi, "_").slice(-150);
    options.method = "POST";
    options.headers = {
      "Content-Type": "application/octet-stream",
      "X-Filename": filename,
      "X-Partner-Atlas": "1",
    };
    options.body = file;
  }
  const response = await fetch(path, options);
  const data = await response.json().catch(() => null);
  if (!response.ok || !data || data.error) {
    throw new Error(data?.error || "Unable to read the prediction. Check the local server.");
  }
  return data;
}

function chooseChain(chains, name) {
  if (!Array.isArray(chains) || !chains.length) throw new Error("No eligible protein chains were found.");
  if (chains.length === 1) return chains[0].id;
  const picker = el("chainPicker"), which = el("whichChain");
  which.replaceChildren(...chains.map(c => new Option((c.id || "(blank)") + " · " + c.length + " residues", c.id)));
  el("filename").textContent = name;
  picker.returnValue = "cancel";
  return new Promise(resolve => {
    picker.addEventListener("close", () => {
      resolve(picker.returnValue === "analyze" ? which.value : null);
    }, {once: true});
    picker.showModal();
  });
}

async function load(file) {
  if (busy) return;
  busy = true;
  message("error");
  el("drop").disabled = el("example").disabled = el("save").disabled = true;
  try {
    if (!file) {
      message("busy", "Opening the bundled example…");
      show(await request("/api/example"), true);
      return;
    }
    if (!/\.(pdb|cif|mmcif)$/i.test(file.name)) throw new Error("Choose a PDB or mmCIF file.");
    if (!file.size || file.size > 32 * 1024 ** 2) throw new Error("Choose a nonempty structure file up to 32 MiB.");
    message("busy", "Reading " + file.name + "…");
    const parsed = await request("/api/chains", file);
    const chain = await chooseChain(parsed.chains, file.name);
    if (chain === null) return;
    message("busy", "Scoring " + file.name + ", chain " + (chain || "(blank)") +
      " locally. ESM-2 may take several minutes on the CPU. Keep this page open.");
    const report = await request("/api/predict?chain=" + encodeURIComponent(chain), file);
    // The ASCII-only transport name can collapse distinct local filenames.
    report.name = file.name;
    show(report, false);
  } catch (error) {
    message("error", error.message + (result ? " The previous structure is still displayed." : ""));
  } finally {
    busy = false;
    message("busy");
    el("example").disabled = el("drop").disabled = false;
    el("save").disabled = !result;
  }
}

function csvText() {
  const fields = ["structure", "chain", "number", "insertion", "residue", "position", "x", "y", "z",
    ...result.tasks.map(t => t.id)];
  const lines = [fields.join(",")];
  const quote = value => {
    // Prevent uploaded chain labels from turning into spreadsheet formulas.
    let text = String(value ?? "");
    if (/^\s*[=+@-]/.test(text)) text = "'" + text;
    return '"' + text.replace(/"/g, '""') + '"';
  };
  for (const r of result.residues) {
    lines.push([quote(result.name), quote(r.chain ?? result.chain), r.num, quote(r.icode),
      quote(r.aa), r.position, ...r.ca, ...r.scores].join(","));
  }
  return lines.join("\r\n") + "\r\n";
}

function imageBlob() {
  const canvas = document.createElement("canvas"), scene = el("scene");
  const ctx = canvas.getContext("2d");
  const scale = scene.width / scene.clientWidth;
  const w = scene.clientWidth, h = scene.clientHeight;
  canvas.width = scene.width;
  canvas.height = Math.ceil((h + 94) * scale);
  ctx.scale(scale, scale);
  ctx.fillStyle = "#0c131e";
  ctx.fillRect(0, 0, w, h + 95);
  ctx.drawImage(scene, 0, 54, w, h);
  ctx.fillStyle = "#f4f8fc";
  ctx.font = "600 15px system-ui";
  ctx.fillText(result.name + " · " + el("chain").textContent + " · " + result.tasks[currentTask].label, 14, 23, w - 28);
  ctx.fillStyle = "#b9c8d5";
  ctx.font = "12px system-ui";
  ctx.fillText(result.model + " · Cα trace · " + entries.length + " residues", 14, 44, w - 28);
  ctx.fillStyle = "#74efd4";
  ctx.fillText("Teal indicates higher contact ranks", 14, h + 74, w - 28);
  if (Number(el("highlights").value)) {
    ctx.fillStyle = "#ffd484";
    ctx.fillText("Gold marks the top " + el("highlights").value + " ranks including ties", 14, h + 89, w - 28);
  }
  return new Promise(resolve => canvas.toBlob(resolve));
}

async function save(format) {
  const basename = (result.name + "_" + (result.chain || "chain")).replace(/[^a-z0-9._-]/gi, "_").slice(-120);
  let blob;
  if (format === "png") blob = await imageBlob();
  if (format === "csv") blob = new Blob([csvText()], {type: "text/csv;charset=utf-8"});
  if (format === "json") blob = new Blob([JSON.stringify(result, null, 2)], {type: "application/json"});
  el("downloads").close();
  if (!blob) return message("error", "Could not render the image.");
  const link = document.createElement("a");
  link.download = basename + (format === "png" ? "_" + result.tasks[currentTask].id : "") + "." + format;
  link.href = URL.createObjectURL(blob);
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

for (const field of ["rank", "residue", "score"]) {
  el(field + "Sort").addEventListener("click", () => {
    descending = sort === field ? !descending : field === "score";
    sort = field;
    renderRows();
  });
}
el("taskSelect").addEventListener("change", event => switchTask(Number(event.target.value)));
el("search").addEventListener("input", renderRows);
el("showSelected").addEventListener("click", () => select(selected));
el("highlights").addEventListener("change", updateHighlights);
el("zoomIn").addEventListener("click", () => view.zoom(1.25));
el("zoomOut").addEventListener("click", () => view.zoom(.8));
el("fit").addEventListener("click", () => view.reset());
el("focus").addEventListener("click", () => view.focus());
table.addEventListener("click", event => {
  const row = event.target.closest("tr");
  if (row) select(Number(row.dataset.index));
});
table.addEventListener("keydown", event => {
  const row = event.target.closest("tr");
  if (!row) return;
  const destinations = {
    ArrowDown: row.nextElementSibling, ArrowUp: row.previousElementSibling,
    Home: table.firstElementChild, End: table.lastElementChild,
  };
  if (!Object.hasOwn(destinations, event.key)) return;
  event.preventDefault();
  const next = destinations[event.key];
  if (!next) return;
  select(Number(next.dataset.index));
  next.querySelector("button").focus({preventScroll: true});
});
table.addEventListener("pointerover", event => {
  const row = event.target.closest("tr");
  if (row && event.pointerType !== "touch") hover(Number(row.dataset.index));
});
table.addEventListener("pointerleave", () => hover(null));
el("help").addEventListener("click", () => el("guide").showModal());
el("example").addEventListener("click", () => load());
el("drop").addEventListener("click", () => el("file").click());
el("file").addEventListener("change", event => {
  const file = event.target.files[0];
  event.target.value = "";
  if (file) load(file);
});
document.addEventListener("dragover", event => {
  event.preventDefault();
  if (!busy && !document.querySelector("dialog[open]") && event.dataTransfer.types.includes("Files")) {
    el("dropMask").hidden = false;
  }
});
document.addEventListener("dragleave", event => {
  if (!event.relatedTarget) el("dropMask").hidden = true;
});
document.addEventListener("drop", event => {
  event.preventDefault();
  el("dropMask").hidden = true;
  if (busy || document.querySelector("dialog[open]")) return;
  const files = event.dataTransfer.files;
  if (files.length !== 1) return message("error", "Drop one structure at a time.");
  load(files[0]);
});
el("save").addEventListener("click", () => el("downloads").showModal());
for (const format of ["csv", "json", "png"]) {
  el(format).addEventListener("click", () => save(format));
}
load();
