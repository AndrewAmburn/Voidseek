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
let source = null, scoringRest = false, stopRequested = false;
let result = null, currentTask = 0, selected = 0, hovered = null;
let entries = [], rows = [], sort = "rank", descending = false, busy = false;
let partnerRanks = [], positionSource;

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
      (data.warnings != null && (!Array.isArray(data.warnings) ||
        !data.warnings.every(w => typeof w === "string"))) ||
      !Array.isArray(data.residues) || !data.residues.length ||
      !data.residues.every(r => finiteVector(r.ca, 3) && finiteVector(r.scores, data.tasks.length)
        && Number.isInteger(r.num) && Number.isInteger(r.position) && typeof r.aa === "string")) {
    throw new Error("The server returned an incomplete prediction. Please check the server version.");
  }
}

function taskButtons() {
  const options = [], buttons = [], ranks = [];
  partnerRanks = result.tasks.map((_, i) => ranksFor(i));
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
    const rank = document.createElement("button");
    rank.append(textNode("span", task.label), document.createElement("strong"));
    rank.addEventListener("click", () => switchTask(i, true));
    ranks.push(rank);
  }
  el("tasks").replaceChildren(...buttons);
  el("taskSelect").replaceChildren(...options);
  el("partnerRanks").replaceChildren(...ranks);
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

// Rank each partner class once per chain, before any table search or sorting.
function ranksFor(task) {
  const indices = result.residues.map((_, i) => i);
  const score = i => result.residues[i].scores[task];
  indices.sort((a, b) => score(b) - score(a));
  const ranks = [];
  for (const [position, i] of indices.entries()) {
    const prior = indices[position - 1];
    ranks[i] = position && score(i) === score(prior) ? ranks[prior] : position + 1;
  }
  return ranks;
}

function showPartnerRanks() {
  const name = entries[selected].name;
  const position = result.residues[selected].position;
  const observed = "Observed " + (selected + 1) + " of " + entries.length;
  const prefix = positionSource === "deposited" ? "Deposited position " :
    positionSource === "sequence" ? "Sequence position " : "Reported position ";
  el("rankResidue").textContent = name + " · Chain " + label(result.chain);
  el("rankPosition").textContent = positionSource === "observed" ? observed
    : prefix + position + (position === selected + 1 ? "" : " · " + observed);
  el("rankScope").textContent = "Rank among " + entries.length + " residues";
  for (const [i, button] of [...el("partnerRanks").children].entries()) {
    const rank = partnerRanks[i][selected];
    button.lastElementChild.textContent = "#" + rank;
    button.setAttribute("aria-pressed", String(i === currentTask));
    button.setAttribute("aria-label", result.tasks[i].label + ", " + name +
      ", rank " + rank + " of " + entries.length);
  }
}

function rankEntries(keepSelection) {
  const ranks = partnerRanks[currentTask];
  const n = ranks.length;
  entries = result.residues.map((r, i) => {
    const name = residueName(r);
    const strength = 1 - (ranks[i] - 1) / Math.max(1, n - 1);
    return {
      i, name, score: r.scores[currentTask], rank: ranks[i],
      barWidth: 1 - Math.log(ranks[i]) / Math.log(Math.max(2, n)),
      trace: traceColor(strength), note: name + "  ·  #" + ranks[i],
      lookup: [r.aa, name.replace(/ /g, ""), r.aa + r.num + (r.icode || ""), String(r.num) + (r.icode || "")]
        .map(s => s.toLowerCase()),
    };
  });
  if (!keepSelection) selected = ranks.indexOf(1);
  hovered = null;
  showPartnerRanks();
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
  showPartnerRanks();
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

function switchTask(index, keepSelection = false) {
  currentTask = index;
  for (const [i, button] of [...el("tasks").children].entries()) {
    button.setAttribute("aria-pressed", String(i === index));
  }
  el("taskSelect").value = index;
  el("scene").setAttribute("aria-label", result.tasks[index].label + " contact ranks on a C alpha trace");
  el("search").value = "";
  sort = "rank";
  descending = false;
  rankEntries(keepSelection);
  updateHighlights();
  if (keepSelection) select(selected);
}

function background() {
  return source?.context && el("context").checked
    ? source.chains.filter(c => c.id !== result.chain).concat(source.short) : [];
}

function drawChain(preserve) {
  view.setStructure(result.residues, background(), preserve);
}

const label = id => id || "(blank)";
const eligible = c => c.eligible !== false;

function chainControls() {
  const multi = Boolean(source && source.chains.length + source.short.length > 1);
  el("chainBar").hidden = !multi;
  el("exportLabel").hidden = !multi || source.cache.size < 2;
  const flagged = multi ? source.chains.filter(c => source.cache.get(c.id)?.warnings?.length) : [];
  const names = flagged.slice(0, 4).map(c => label(c.id)).join(", ");
  const tail = flagged.length > 4 ? " and " + (flagged.length - 4) + " more" : "";
  message("chainWarnings", flagged.length && source.cache.size > 1
    ? "Input notes for " + names + tail : "");
  if (!multi) return;
  const {chains, cache, context} = source;
  const count = chains.filter(eligible).length;
  const options = chains.map(c => {
    const state = !eligible(c) ? " · CLI only" : cache.has(c.id) ? " · scored" : "";
    const option = new Option(label(c.id) + " · " + c.length + state, c.id);
    option.disabled = !eligible(c);
    return option;
  });
  for (const c of source.short) {
    const option = new Option(label(c.id) + " · " + c.length + " · below minimum", c.id);
    option.disabled = true;
    options.push(option);
  }
  el("activeChain").replaceChildren(...options);
  el("activeChain").value = result.chain;
  el("activeChain").disabled = busy;
  el("contextLabel").hidden = !context;
  el("scopeNote").textContent = context ? "Chains scored independently" : "Single-chain views · context too large";
  el("scoredCount").textContent = cache.size + " of " + count + " scored";
  el("runRemaining").hidden = scoringRest || cache.size === count;
  el("runRemaining").disabled = busy;
  el("stopBatch").hidden = !scoringRest;
  el("stopBatch").disabled = stopRequested;
}

function show(data, example, preserve = false) {
  validate(data);
  result = data;
  positionSource = example ? "sequence" : source.chains.find(c => c.id === data.chain).position_source;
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
  const notes = [...(data.warnings || [])];
  if (source?.short.length) {
    const {short, minimum} = source;
    const list = short.slice(0, 4).map(c => label(c.id) + " (" + c.length + " residues)").join(", ");
    const tail = short.length > 4 ? " and " + (short.length - 4) + " more" : "";
    notes.push("Unscored " + (short.length === 1 ? "chain " : "chains ") + list + tail +
      ". Scoring requires at least " + minimum.residues + " observed residues and " +
      minimum.atoms + " heavy atoms per chain.");
  }
  message("warnings", notes.join(" "));
  el("results").hidden = false;
  chainControls();
  drawChain(preserve);
  taskButtons();
  switchTask(preserve ? currentTask : data.tasks.findIndex(t => t.id === "small_molecule"));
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

function chooseChain(chains, name, canBatch) {
  if (!Array.isArray(chains) || !chains.length) throw new Error("No eligible protein chains were found.");
  if (!chains.some(eligible)) throw new Error("All chains exceed 2,048 sequence residues. Use the CLI.");
  if (chains.length === 1) return {id: chains[0].id, all: false};
  const picker = el("chainPicker"), which = el("whichChain");
  which.replaceChildren(...chains.map(c => {
    const option = new Option(label(c.id) + " · " + c.length + " residues" +
      (eligible(c) ? "" : " · CLI only"), c.id);
    option.disabled = !eligible(c);
    return option;
  }));
  which.value = chains.find(eligible).id;
  el("filename").textContent = name;
  el("batchChoice").hidden = !canBatch;
  el("batchAll").checked = false;
  el("batchCaption").textContent = chains.length === 2 ? "Score both chains now" : "Score all " + chains.length + " chains now";
  picker.returnValue = "cancel";
  return new Promise(resolve => {
    picker.addEventListener("close", () => {
      resolve(picker.returnValue === "analyze"
        ? {id: which.value, all: canBatch && el("batchAll").checked} : null);
    }, {once: true});
    picker.showModal();
  });
}

async function run(action) {
  if (busy) return;
  busy = true;
  message("error");
  el("drop").disabled = el("example").disabled = el("save").disabled = true;
  chainControls();
  try {
    await action();
  } catch (error) {
    message("error", error.message + (result ? " The active prediction is still displayed." : ""));
  } finally {
    busy = scoringRest = stopRequested = false;
    message("busy");
    el("example").disabled = el("drop").disabled = false;
    el("save").disabled = !result;
    chainControls();
  }
}

async function analyze(session, id) {
  if (session.cache.has(id)) return session.cache.get(id);
  const item = session.chains.find(c => c.id === id);
  if (!item || !eligible(item)) throw new Error("This chain is unavailable in the viewer.");
  const {file} = session;
  message("busy", "Scoring " + file.name + ", chain " + label(id) +
    " locally. ESM-2 may take several minutes on the CPU. Keep this page open.");
  const report = await request("/api/predict?chain=" + encodeURIComponent(id), file);
  return accept(session, item, report);
}

function accept(session, item, report) {
  const {file} = session, {id} = item;
  validate(report);
  if (report.chain !== id || report.residues.length !== item.length ||
      report.residues.some(r => r.chain !== id)) {
    throw new Error("Prediction does not match the selected chain.");
  }
  // A single CSV header and the active task index must apply to every chain.
  const first = session.cache.values().next().value;
  if (!report.model || report.score_type !== "logit" ||
      (first && (report.model !== first.model ||
        report.tasks.some((task, i) => task.id !== first.tasks[i].id)))) {
    throw new Error("Model or task order changed. Reload the structure to start a new analysis.");
  }
  report.name = file.name;
  session.cache.set(id, report);
  return report;
}

function load(file) {
  return run(async () => {
    if (!file) {
      message("busy", "Opening the bundled example…");
      const example = await request("/api/example");
      validate(example);
      source = null;
      show(example, true);
      return;
    }
    if (!/\.(pdb|cif|mmcif)$/i.test(file.name)) throw new Error("Choose a PDB or mmCIF file.");
    if (!file.size || file.size > 32 * 1024 ** 2) throw new Error("Choose a nonempty structure file up to 32 MiB.");
    message("busy", "Reading " + file.name + "…");
    const {chains, can_batch: canBatch, context_only: short = [], minimum} = await request("/api/chains?context=1", file);
    const choice = await chooseChain(chains, file.name, canBatch === true);
    if (choice === null) return;
    const session = {file, chains, short, minimum, cache: new Map(),
      context: chains.concat(short).every(c => c.trace?.length === c.length)};
    if (choice.all) {
      message("busy", "Scoring " + chains.length + " chains independently. Keep this page open.");
      const {reports} = await request("/api/score-all", file);
      if (!Array.isArray(reports) || reports.length !== chains.length) {
        throw new Error("Incomplete batch. Please reopen the structure.");
      }
      // All reports must pass validation before this file can replace the active one.
      reports.forEach((report, i) => accept(session, chains[i], report));
    }
    const report = await analyze(session, choice.id);
    source = session;
    el("context").checked = true;
    show(report, false);
  });
}

function switchChain(id) {
  return run(async () => show(await analyze(source, id), false, true));
}

function scoreRemaining() {
  return run(async () => {
    scoringRest = true;
    chainControls();
    for (const c of source.chains.filter(eligible)) {
      if (stopRequested) break;
      if (source.cache.has(c.id)) continue;
      await analyze(source, c.id);
      chainControls();
    }
  });
}

function csvText(reports) {
  const fields = ["structure", "chain", "number", "insertion", "residue", "position", "x", "y", "z",
    ...reports[0].tasks.map(t => t.id)];
  const lines = [fields.join(",")];
  const quote = value => {
    // Prevent uploaded chain labels from turning into spreadsheet formulas.
    let text = String(value ?? "");
    if (/^\s*[=+@-]/.test(text)) text = "'" + text;
    return '"' + text.replace(/"/g, '""') + '"';
  };
  for (const report of reports) for (const r of report.residues) {
    lines.push([quote(report.name), quote(r.chain ?? report.chain), r.num, quote(r.icode),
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
  ctx.fillText(background().length ? "Active chain scored alone · Purple chains are context only" : "Teal indicates higher contact ranks", 14, h + 74, w - 28);
  if (Number(el("highlights").value)) {
    ctx.fillStyle = "#ffd484";
    ctx.fillText("Gold marks the top " + el("highlights").value + " ranks including ties", 14, h + 89, w - 28);
  }
  return new Promise(resolve => canvas.toBlob(resolve));
}

function exportReports() {
  if (el("exportLabel").hidden || el("exportScope").value !== "all") return [result];
  return source.chains.filter(c => source.cache.has(c.id)).map(c => source.cache.get(c.id));
}

function exportWarnings() {
  const flagged = exportReports().filter(report => report.warnings?.length);
  const list = el("warningList");
  list.replaceChildren(...flagged.map(report =>
    textNode("li", "Chain " + label(report.chain) + " · " + report.warnings.join(" "))));
  list.scrollTop = 0;
  el("exportWarnings").hidden = !flagged.length;
  el("exportNote").textContent = flagged.length
    ? "Input notes for " + flagged.length + (flagged.length === 1 ? " chain" : " chains") +
      ". JSON preserves these notes. CSV omits them." : "";
}

async function save(format) {
  const reports = format === "png" ? [result] : exportReports();
  const all = reports.length > 1;
  const basename = (result.name + "_" + (all ? "scored_chains" : result.chain || "chain")).replace(/[^a-z0-9._-]/gi, "_").slice(-120);
  let blob;
  if (format === "png") blob = await imageBlob();
  if (format === "csv") blob = new Blob([csvText(reports)], {type: "text/csv;charset=utf-8"});
  if (format === "json") blob = new Blob([JSON.stringify(all ? reports : result, null, 2)], {type: "application/json"});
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
// Keyboard selection scrolls the table. A row moving under a stationary
// pointer must not replace the selected residue on the structure.
table.addEventListener("pointermove", event => {
  const row = event.target.closest("tr");
  if (row && event.pointerType !== "touch") hover(Number(row.dataset.index));
});
table.addEventListener("pointerleave", () => hover(null));
el("scroll").addEventListener("scroll", () => {
  if (table.matches(":hover")) hover(null);
});
el("help").addEventListener("click", () => {
  el("guide").showModal();
  el("guide").scrollTop = 0;
});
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
el("activeChain").addEventListener("change", event => switchChain(event.target.value));
el("runRemaining").addEventListener("click", scoreRemaining);
el("stopBatch").addEventListener("click", () => {
  stopRequested = true;
  chainControls();
});
el("context").addEventListener("change", () => {
  drawChain(true);
  view.setSelection(selected, hovered);
});
el("save").addEventListener("click", () => {
  el("exportScope").value = "one";
  exportWarnings();
  el("downloads").showModal();
});
el("exportScope").addEventListener("change", exportWarnings);
for (const format of ["csv", "json", "png"]) {
  el(format).addEventListener("click", () => save(format));
}
load();
