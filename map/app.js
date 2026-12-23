// The map page. It replays saved results and never simulates. No libraries, no build step.
//
// The data files in data/ call HareMap.manifest, HareMap.squares and HareMap.setup (see
// make_map_data.py for their format). Only the squares and one setup load at first; any other
// setup loads when it is first chosen, so adding all 18 setups does not slow the first visit.
//
// The choices (mismatch cost, snow future, movement, and any setting added later) are read from
// the manifest. Nothing here names a setting, so a new one appears without a change to this file.
(function () {
  "use strict";

  const MISSING = 65535;
  const PLAY_YEARS_PER_SECOND = 8;
  const PAUSE_AT_TODAY_MS = 1200;
  const NO_HARES = "#b8b0a6";    // a square where every run died out
  const FOCUS = "#1a73e8";
  const MAX_CELL = 120;           // pixels; keeps a map of a few squares from becoming huge

  // Brown share 0..100%, light to dark. Lightness only goes one way, so it also reads in grey.
  const STOPS = [
    [0.00, [248, 246, 239]],
    [0.25, [233, 211, 158]],
    [0.50, [201, 150, 80]],
    [0.75, [139, 85, 38]],
    [1.00, [64, 34, 14]],
  ];

  const INK = "#2a2520";
  const TODAY = "#0b5f6b";

  const state = {
    manifest: null, squares: null, setups: {}, spreads: {}, setupId: null, selection: {},
    year: null, playing: false, hover: -1, pinned: -1, grid: null,
    records: null, showRecords: {}, loadToken: 0,
  };

  const $ = (id) => document.getElementById(id);

  // ---- data hooks called by the data files -------------------------------------------------

  function decode(base64, count) {
    const text = atob(base64);
    if (text.length !== count * 2) throw new Error("a data file has the wrong size");
    const out = new Uint16Array(count);
    for (let i = 0; i < count; i++) out[i] = text.charCodeAt(2 * i) | (text.charCodeAt(2 * i + 1) << 8);
    return out;
  }

  const yearCount = () => state.manifest.lastYear - state.manifest.firstYear + 1;
  // Where square s in the current year sits in a setup's arrays (square-major, see make_map_data.py).
  const cellIndex = (s) => s * yearCount() + (state.year - state.manifest.firstYear);

  function addSetup(id, data) {
    const count = state.squares.ids.length * yearCount();
    state.setups[id] = {
      repeats: data.repeats, brown: decode(data.brown, count), hares: decode(data.hares, count),
    };
  }

  function addSpread(id, data) {
    const count = state.squares.ids.length * yearCount();
    state.spreads[id] = { low: decode(data.low, count), high: decode(data.high, count) };
  }

  // Loads data/<prefix>-<id>.js, which calls HareMap.<prefix>. Resolves when it has arrived.
  function loadData(prefix, store, id, what) {
    if (store[id]) return Promise.resolve();
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "data/" + prefix + "-" + encodeURIComponent(id) + ".js";
      script.onload = () => (store[id] ? resolve() : reject(new Error(what + " " + id + " did not load")));
      script.onerror = () => reject(new Error("could not load " + what + " for " + id));
      document.head.appendChild(script);
    });
  }
  const loadSetup = (id) => loadData("setup", state.setups, id, "results");
  const loadSpread = (id) => loadData("spread", state.spreads, id, "the range of runs");

  // ---- colour -------------------------------------------------------------------------------

  const LUT = (() => {
    const lut = [];
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      let k = 1;
      while (k < STOPS.length - 1 && t > STOPS[k][0]) k++;
      const [t0, c0] = STOPS[k - 1], [t1, c1] = STOPS[k];
      const f = (t - t0) / (t1 - t0);
      const rgb = c0.map((v, j) => Math.round(v + (c1[j] - v) * f));
      const light = (0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]) / 255;
      lut.push({ css: "rgb(" + rgb.join(",") + ")", text: light > 0.55 ? "#2a2520" : "#ffffff" });
    }
    return lut;
  })();

  const colorOf = (tenths) => LUT[Math.round((tenths / 1000) * 255)];

  // ---- drawing ------------------------------------------------------------------------------

  function buildGrid() {
    const { rows, columns } = state.squares;
    const rowMin = Math.min(...rows), rowMax = Math.max(...rows);
    const colMin = Math.min(...columns), colMax = Math.max(...columns);
    const nRows = rowMax - rowMin + 1, nCols = colMax - colMin + 1;
    const at = new Int32Array(nRows * nCols).fill(-1);
    const cellOf = new Int32Array(rows.length);
    rows.forEach((r, i) => { cellOf[i] = (r - rowMin) * nCols + (columns[i] - colMin); at[cellOf[i]] = i; });
    state.grid = { nRows, nCols, at, cellOf, rowMin, colMin, cell: 0 };
  }

  function sizeCanvas() {
    const g = state.grid, canvas = $("map");
    const panel = $("map-panel");
    const style = getComputedStyle(panel);
    const room = panel.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    // Also at most 60% of the window's height, so the slider is never pushed off the screen.
    const tall = Math.floor((window.innerHeight * 0.6) / g.nRows);
    g.cell = Math.max(4, Math.min(MAX_CELL, Math.floor(room / g.nCols), tall));
    const dpr = window.devicePixelRatio || 1;
    const w = g.cell * g.nCols, h = g.cell * g.nRows;
    canvas.style.width = w + "px";
    canvas.style.height = h + "px";
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function draw() {
    const g = state.grid, setup = state.setups[state.setupId];
    if (!g || !setup) return;
    const ctx = $("map").getContext("2d");
    const gap = g.cell >= 24 ? 2 : g.cell >= 8 ? 1 : 0;
    ctx.clearRect(0, 0, g.nCols * g.cell, g.nRows * g.cell);
    ctx.font = "600 " + Math.min(18, Math.floor(g.cell / 3)) + "px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (let r = 0; r < g.nRows; r++) {
      for (let c = 0; c < g.nCols; c++) {
        const s = g.at[r * g.nCols + c];
        if (s < 0) continue;
        const v = setup.brown[cellIndex(s)];
        const x = c * g.cell, y = r * g.cell;
        if (v === MISSING) {   // no hares left in any run
          ctx.fillStyle = NO_HARES;
          ctx.fillRect(x + gap / 2, y + gap / 2, g.cell - gap, g.cell - gap);
          continue;
        }
        const color = colorOf(v);
        ctx.fillStyle = color.css;
        ctx.fillRect(x + gap / 2, y + gap / 2, g.cell - gap, g.cell - gap);
        if (g.cell >= 40) {
          ctx.fillStyle = color.text;
          ctx.fillText(state.squares.ids[s], x + g.cell / 2, y + g.cell / 2);
        }
      }
    }
    drawRecords(ctx);
    const shown = shownCell();
    if (shown >= 0) {
      const r = Math.floor(shown / g.nCols), c = shown % g.nCols;
      ctx.lineWidth = 3;
      ctx.strokeStyle = FOCUS;
      ctx.strokeRect(c * g.cell + 1.5, r * g.cell + 1.5, g.cell - 3, g.cell - 3);
    }
  }

  // ---- text that goes with the picture --------------------------------------------------------

  // The square under the mouse, else the one last clicked, tapped or reached with the keys.
  function shownCell() {
    const cells = state.grid.at;
    if (state.hover >= 0 && cells[state.hover] >= 0) return state.hover;
    return state.pinned >= 0 && cells[state.pinned] >= 0 ? state.pinned : -1;
  }

  const selectedSquare = () => (state.pinned >= 0 ? state.grid.at[state.pinned] : -1);
  const samplePrefix = () => (state.manifest.sample ? "Sample " : "");
  const capital = (text) => text.charAt(0).toUpperCase() + text.slice(1);
  const squareName = (s) => capital(samplePrefix() + "square " + state.squares.ids[s]);
  const HINT = "Point at, tap or use the arrow keys or the Square list below to read a square's brown share and number of hares.";

  function squareText(s) {
    const setup = state.setups[state.setupId], i = cellIndex(s);
    if (setup.brown[i] === MISSING) return squareName(s) + ": no hares left in any run in " + state.year;
    return squareName(s) + ": brown share " + (setup.brown[i] / 10).toFixed(1) + "%, " + setup.hares[i] + " hares";
  }

  function updateText() {
    const m = state.manifest, setup = state.setups[state.setupId];
    $("year").textContent = state.year;
    $("slider").value = state.year;
    $("slider").setAttribute("aria-valuetext", state.year + (state.year === m.today ? ", today" : state.year > m.today ? ", after today" : ""));

    const badge = $("badge");
    badge.className = "badge";
    if (state.year === m.today) { badge.textContent = "Today"; badge.classList.add("today"); }
    else if (state.year < m.today) badge.textContent = "Simulated past";
    else { badge.textContent = "After today: a what-if, not a forecast"; badge.classList.add("future"); }

    // Brown share of all hares in the area: each square counts in proportion to its hares.
    let brownHares = 0, hares = 0;
    for (let s = 0; s < state.squares.ids.length; s++) {
      const h = setup.hares[cellIndex(s)], v = setup.brown[cellIndex(s)];
      hares += h;
      if (v !== MISSING) brownHares += (v / 1000) * h;
    }
    const mean = hares ? ((100 * brownHares) / hares).toFixed(1) : "–";
    $("summary").textContent = "All " + state.squares.ids.length + " square" + (state.squares.ids.length === 1 ? "" : "s") +
      ": brown share " + mean + "%, " + Math.round(hares).toLocaleString() + " hares";
    $("map").setAttribute("aria-label", (m.sample ? "Sample map. " : "Map. ") + "Year " + state.year +
      ". Squares colored by brown share. Brown share of all hares " + mean + "%. Use the arrow keys to move between squares.");
    const shown = shownCell();
    $("hover-line").textContent = shown >= 0 ? squareText(state.grid.at[shown]) : HINT;
  }

  // ---- real hare records ----------------------------------------------------------------------

  const COLOR_WORDS = [["white", "white"], ["brown", "brown"], ["mixed", "mixed"], ["unclear", "unclear"],
                       ["no hare", "photos with no hare"], ["unlabeled", "with no color recorded"]];

  // The records of one layer ("then" or "now") in each square: {square name: [rows]}.
  function indexRecords() {
    const by = {};
    if (!state.records) return by;
    for (const row of state.records.rows) {
      const layer = by[row.layer] = by[row.layer] || {};
      (layer[row.square] = layer[row.square] || []).push(row);
    }
    return by;
  }
  let recordIndex = {};

  // "white", "brown", "both" or "unknown" for the marker, or null when only no-hare photos exist.
  function markerKind(rows) {
    let white = 0, brown = 0, other = 0;
    for (const r of rows) {
      if (r.color === "white") white += r.n;
      else if (r.color === "brown") brown += r.n;
      else if (r.color !== "no hare") other += r.n;
    }
    if (white && brown) return "both";
    return white ? "white" : brown ? "brown" : other ? "unknown" : null;
  }

  function recordsAvailable(layer) {
    return !!state.records && !state.manifest.sample && state.records.layers.some((l) => l.id === layer);
  }

  function drawMarker(ctx, shape, x, y, r, kind) {
    const path = () => {
      ctx.beginPath();
      if (shape === "circle") ctx.arc(x, y, r, 0, 2 * Math.PI);
      else { ctx.moveTo(x, y - r * 1.25); ctx.lineTo(x + r * 1.25, y); ctx.lineTo(x, y + r * 1.25); ctx.lineTo(x - r * 1.25, y); ctx.closePath(); }
    };
    // A light halo under a dark edge, so the marker shows on any square color.
    path(); ctx.lineWidth = 4; ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.stroke();
    path();
    if (kind === "unknown") ctx.fillStyle = "rgba(255,255,255,0.35)";
    else ctx.fillStyle = kind === "brown" ? "#3a1f0c" : "#ffffff";
    ctx.fill();
    if (kind === "both") {
      ctx.save(); path(); ctx.clip();
      ctx.fillStyle = "#3a1f0c"; ctx.fillRect(x, y - r * 2, r * 2, r * 4);
      ctx.restore();
    }
    path(); ctx.lineWidth = 1.5; ctx.strokeStyle = INK;
    if (kind === "unknown") ctx.setLineDash([2, 2]);
    ctx.stroke(); ctx.setLineDash([]);
  }

  function drawRecords(ctx) {
    const g = state.grid;
    if (g.cell < 6) return;
    const r = Math.max(3, Math.min(8, g.cell * 0.21));
    for (const layer of ["then", "now"]) {
      if (!state.showRecords[layer] || !recordsAvailable(layer)) continue;
      const bySquare = recordIndex[layer] || {};
      for (let s = 0; s < state.squares.ids.length; s++) {
        const rows = bySquare[state.squares.ids[s]];
        const kind = rows && markerKind(rows);
        if (!kind) continue;
        const cell = g.cellOf[s], cx = (cell % g.nCols) * g.cell, cy = Math.floor(cell / g.nCols) * g.cell;
        if (layer === "then") drawMarker(ctx, "circle", cx + r + 3, cy + r + 3, r, kind);
        else drawMarker(ctx, "diamond", cx + g.cell - r * 1.25 - 3, cy + g.cell - r * 1.25 - 3, r, kind);
      }
    }
  }

  function recordWords(rows) {
    const parts = [];
    for (const [color, words] of COLOR_WORDS) {
      const n = rows.filter((r) => r.color === color).reduce((a, r) => a + r.n, 0);
      if (n) parts.push(n + " " + words);
    }
    const unsure = rows.reduce((a, r) => a + r.uncertain, 0);
    return parts.join(", ") + (unsure ? " (" + unsure + " with a location that may be off)" : "");
  }

  function buildRecordsBox() {
    const box = $("records-layers"), note = $("records-note");
    box.textContent = "";
    const notes = [];
    for (const def of [["then", "Then records", "before 1960"], ["now", "Now records", "since 2000"]]) {
      const [id, fallback, detail] = def;
      const layer = state.records && state.records.layers.find((l) => l.id === id);
      const label = document.createElement("label");
      label.className = "record-toggle";
      const input = document.createElement("input");
      input.type = "checkbox"; input.id = "show-" + id;
      input.checked = !!state.showRecords[id];
      input.disabled = !recordsAvailable(id);
      input.addEventListener("change", () => { state.showRecords[id] = input.checked; draw(); updateSquarePanel(); });
      label.append(input, " " + (layer ? layer.label : fallback) + " (" + (layer ? layer.detail : detail) + ")");
      box.appendChild(label);
      if (layer) notes.push(layer.label + ": " + layer.inArea + " in this area, " + layer.knownColor +
        " with a known color; " + layer.outside + " more lie outside it or have no usable place.");
    }
    if (!state.records) note.textContent = "Real hare records have not been added to this map yet. This is where the then and now records will appear.";
    else if (state.manifest.sample) note.textContent = "Not shown on the sample: its squares are made up, so real records would land in the wrong places.";
    else note.textContent = notes.join(" ");
  }

  // ---- one square over time -------------------------------------------------------------------

  function squareValues(s) {
    const n = yearCount(), setup = state.setups[state.setupId], spread = state.spreads[state.setupId];
    const part = (a) => a.subarray(s * n, (s + 1) * n);
    return { brown: part(setup.brown), hares: part(setup.hares), low: spread && part(spread.low), high: spread && part(spread.high) };
  }

  function niceMax(max) {
    if (max <= 10) return 10;
    const step = Math.pow(10, Math.floor(Math.log10(max)));
    return Math.ceil(max / step) * step;
  }

  // One small line chart. values are the saved whole numbers; divide by `scale` to get the shown unit.
  function drawChart(canvas, o) {
    const m = state.manifest, n = yearCount();
    const width = Math.max(200, canvas.parentElement.clientWidth), height = 150;
    const dpr = window.devicePixelRatio || 1;
    canvas.style.width = width + "px"; canvas.style.height = height + "px";
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const L = 46, R = 20, T = 14, B = 24, w = width - L - R, h = height - T - B;
    const x = (year) => L + ((year - m.firstYear) / (m.lastYear - m.firstYear)) * w;
    const y = (v) => T + h - (v / o.max) * h;

    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, width, height);
    // After today: a lighter, hatched strip, as on the timeline.
    ctx.fillStyle = "#efe8dc"; ctx.fillRect(x(m.today), T, L + w - x(m.today), h);
    ctx.font = "12px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "right";
    ctx.strokeStyle = "#ddd6cb"; ctx.lineWidth = 1; ctx.fillStyle = "#6a6158";
    for (const frac of [0, 0.5, 1]) {
      const v = o.max * frac, yy = Math.round(y(v)) + 0.5;
      ctx.beginPath(); ctx.moveTo(L, yy); ctx.lineTo(L + w, yy); ctx.stroke();
      ctx.fillText(o.format(v), L - 6, yy);
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (let year = Math.ceil(m.firstYear / 25) * 25; year <= m.lastYear; year += 25) ctx.fillText(String(year), x(year), T + h + 6);

    // Runs of years that have a value; a gap (no hares left) breaks the line.
    const segments = (get) => {
      const out = []; let cur = null;
      for (let i = 0; i < n; i++) {
        const v = get(i);
        if (v === MISSING || v === undefined) { cur = null; continue; }
        if (!cur) out.push(cur = []);
        cur.push(i);
      }
      return out;
    };
    if (o.low && o.high) {
      ctx.fillStyle = "rgba(92,70,48,0.22)";
      for (const seg of segments((i) => (o.low[i] === MISSING || o.high[i] === MISSING ? MISSING : 1))) {
        ctx.beginPath();
        seg.forEach((i, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, x(m.firstYear + i), y(o.high[i] / o.scale)));
        for (let k = seg.length - 1; k >= 0; k--) ctx.lineTo(x(m.firstYear + seg[k]), y(o.low[seg[k]] / o.scale));
        ctx.closePath(); ctx.fill();
      }
    }
    ctx.lineWidth = 2; ctx.strokeStyle = o.color; ctx.lineJoin = "round";
    for (const seg of segments((i) => o.values[i])) {
      ctx.beginPath();
      seg.forEach((i, k) => (k ? ctx.lineTo : ctx.moveTo).call(ctx, x(m.firstYear + i), y(o.values[i] / o.scale)));
      if (seg.length === 1) ctx.arc(x(m.firstYear + seg[0]), y(o.values[seg[0]] / o.scale), 2, 0, 2 * Math.PI);
      ctx.stroke();
    }
    // Today, and the year the slider is on.
    ctx.strokeStyle = TODAY; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(x(m.today), T); ctx.lineTo(x(m.today), T + h); ctx.stroke();
    ctx.fillStyle = "#6a6158"; ctx.textAlign = "right"; ctx.textBaseline = "bottom";
    ctx.fillText("After today: what-if", L + w - 4, T + h - 4);
    ctx.fillStyle = TODAY; ctx.textAlign = x(m.today) > L + w - 40 ? "right" : "left"; ctx.textBaseline = "bottom";
    ctx.fillText("Today", x(m.today) + (ctx.textAlign === "left" ? 4 : -4), T + 11);
    ctx.setLineDash([4, 3]); ctx.strokeStyle = INK; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(x(state.year), T); ctx.lineTo(x(state.year), T + h); ctx.stroke(); ctx.setLineDash([]);
    const here = o.values[state.year - m.firstYear];
    if (here !== MISSING) {
      ctx.fillStyle = INK; ctx.beginPath(); ctx.arc(x(state.year), y(here / o.scale), 4, 0, 2 * Math.PI); ctx.fill();
    }
  }

  function describeSquare(s) {
    const m = state.manifest, v = squareValues(s), n = yearCount();
    const at = (year) => {
      const i = year - m.firstYear;
      return v.brown[i] === MISSING ? "no hares left" : "brown share " + (v.brown[i] / 10).toFixed(1) + "% with " + v.hares[i] + " hares";
    };
    return squareName(s) + ". In " + m.firstYear + ": " + at(m.firstYear) + ". Today (" + m.today + "): " + at(m.today) +
      ". In " + m.lastYear + ": " + at(m.lastYear) + ".";
  }

  // The charts and summary: redrawn whenever the year, setup or square changes.
  function updateSquareCharts() {
    const s = selectedSquare(), m = state.manifest;
    if (s < 0 || !state.setupId) return;
    const v = squareValues(s);
    const summary = describeSquare(s);
    $("square-summary").textContent = summary;
    const brown = $("chart-brown"), hares = $("chart-hares");
    brown.setAttribute("aria-label", (m.sample ? "Sample. " : "") + "Brown share by year. " + summary);
    hares.setAttribute("aria-label", (m.sample ? "Sample. " : "") + "Number of hares by year. " + summary);
    drawChart(brown, { values: v.brown, low: v.low, high: v.high, scale: 10, max: 100, color: "#5c4630", format: (x) => x + "%" });
    let top = 0;
    for (let i = 0; i < v.hares.length; i++) top = Math.max(top, v.hares[i]);
    drawChart(hares, { values: v.hares, scale: 1, max: niceMax(top), color: "#2f5f86", format: (x) => String(Math.round(x)) });
    const id = state.setupId;
    if (!state.spreads[id] && !pendingSpread[id]) {   // the shaded band arrives a moment later; the line is already there
      pendingSpread[id] = true;
      loadSpread(id).then(() => { if (id === state.setupId) updateSquareCharts(); }).catch(() => {})
        .then(() => { pendingSpread[id] = false; });
    }
  }
  const pendingSpread = {};

  // The whole panel: also the square list and the records, which do not change with the year.
  function updateSquarePanel() {
    const s = selectedSquare();
    $("square-select").value = s >= 0 ? String(s) : "";
    $("square-empty").hidden = s >= 0;
    $("square-detail").hidden = s < 0;
    if (s < 0 || !state.setupId) return;
    updateSquareCharts();

    const box = $("square-records");
    box.textContent = "";
    const name = state.squares.ids[s];
    const lines = [];
    for (const layer of ["then", "now"]) {
      if (!recordsAvailable(layer)) continue;
      const def = state.records.layers.find((l) => l.id === layer);
      const rows = (recordIndex[layer] || {})[name] || [];
      const bySource = {};
      rows.forEach((r) => (bySource[r.source] = bySource[r.source] || []).push(r));
      const text = rows.length ? Object.keys(bySource).sort().map((src) => src + ": " + recordWords(bySource[src])).join("; ") : "none in this square";
      lines.push([def.label + " (" + def.detail + ")", text]);
    }
    if (lines.length) {
      const h = document.createElement("h3"); h.textContent = "Real hare records in this square"; box.appendChild(h);
      const ul = document.createElement("ul");
      for (const [label, text] of lines) { const li = document.createElement("li"); const b = document.createElement("strong"); b.textContent = label + ": "; li.append(b, text); ul.appendChild(li); }
      box.appendChild(ul);
      const p = document.createElement("p"); p.className = "records-warning";
      p.textContent = "Collected records, not a survey. The simulated numbers above are not meant to match them one for one.";
      box.appendChild(p);
    }
  }

  function setPinned(cell) {
    state.pinned = cell;
    updateText(); draw(); updateSquarePanel();
    const s = selectedSquare();
    $("status").textContent = s >= 0 ? squareText(s) : "No square selected";
  }

  function moveSelection(dr, dc) {
    const g = state.grid;
    let r, c;
    if (state.pinned < 0) {   // the first arrow press picks the first square
      const first = g.at.findIndex((v) => v >= 0);
      if (first >= 0) setPinned(first);
      return;
    }
    r = Math.floor(state.pinned / g.nCols); c = state.pinned % g.nCols;
    for (;;) {   // keep going over gaps, such as left-out water squares
      r += dr; c += dc;
      if (r < 0 || c < 0 || r >= g.nRows || c >= g.nCols) return;
      if (g.at[r * g.nCols + c] >= 0) { setPinned(r * g.nCols + c); return; }
    }
  }

  function setYear(year) {
    const m = state.manifest;
    state.year = Math.max(m.firstYear, Math.min(m.lastYear, Math.round(year)));
    updateText();
    draw();
    updateSquareCharts();
  }

  // ---- play ---------------------------------------------------------------------------------

  let frame = null, last = 0, carry = 0, holdUntil = 0;

  function tick(now) {
    if (!state.playing) return;
    const m = state.manifest;
    if (now < holdUntil) { last = now; frame = requestAnimationFrame(tick); return; }
    carry += ((now - last) / 1000) * PLAY_YEARS_PER_SECOND;
    last = now;
    while (carry >= 1 && state.year < m.lastYear) {
      carry -= 1;
      setYear(state.year + 1);
      if (state.year === m.today) { holdUntil = now + PAUSE_AT_TODAY_MS; carry = 0; break; }
    }
    if (state.year >= m.lastYear) { stop(); return; }
    frame = requestAnimationFrame(tick);
  }

  function start() {
    if (state.year >= state.manifest.lastYear) setYear(state.manifest.firstYear);
    state.playing = true;
    carry = 0; holdUntil = 0; last = performance.now();
    $("play").textContent = "❚❚ Pause";
    $("play").setAttribute("aria-label", "Pause");
    frame = requestAnimationFrame(tick);
  }

  function stop() {
    state.playing = false;
    if (frame) cancelAnimationFrame(frame);
    $("play").textContent = "▶ Play";
    $("play").setAttribute("aria-label", "Play");
  }

  // ---- the choices ----------------------------------------------------------------------------

  const sameValue = (a, b) => a === b;
  const findSetup = (selection) => state.manifest.setups.find((s) =>
    state.manifest.choices.every((c) => sameValue(s.settings[c.key], selection[c.key])));

  // The setup with this one option that keeps the most of what is already chosen.
  function nearestSetup(key, value) {
    let best = null, bestScore = -1;
    for (const s of state.manifest.setups) {
      if (!sameValue(s.settings[key], value)) continue;
      const score = state.manifest.choices.filter((c) => c.key !== key && sameValue(s.settings[c.key], state.selection[c.key])).length;
      if (score > bestScore) { best = s; bestScore = score; }
    }
    return best;
  }

  function buildChoices() {
    const m = state.manifest, box = $("choices");
    box.textContent = "";
    $("choices-panel").hidden = m.choices.length === 0;
    m.choices.forEach((choice, ci) => {
      const set = document.createElement("fieldset");
      set.className = "choice";
      const legend = document.createElement("legend");
      legend.textContent = choice.title;
      set.appendChild(legend);
      const options = document.createElement("div");
      options.className = "options";
      choice.options.forEach((option, oi) => {
        const label = document.createElement("label");
        const input = document.createElement("input");
        input.type = "radio"; input.name = "choice-" + ci; input.value = String(oi);
        input.addEventListener("change", () => { if (input.checked) onChoice(choice, option.value); });
        const span = document.createElement("span");
        span.textContent = option.label;
        label.append(input, span);
        options.appendChild(label);
      });
      set.appendChild(options);
      if (choice.help) {
        const details = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = "What is this?";
        const p = document.createElement("p");
        p.textContent = choice.help;
        details.append(summary, p);
        set.appendChild(details);
      }
      box.appendChild(set);
    });
    syncChoices();
  }

  // Make the buttons show the chosen setup.
  function syncChoices() {
    state.manifest.choices.forEach((choice, ci) => {
      const inputs = document.querySelectorAll('input[name="choice-' + ci + '"]');
      choice.options.forEach((option, oi) => { inputs[oi].checked = sameValue(option.value, state.selection[choice.key]); });
    });
  }

  function onChoice(choice, value) {
    const wanted = Object.assign({}, state.selection, { [choice.key]: value });
    let setup = findSetup(wanted), notice = "";
    if (!setup) {   // not every combination was run: keep this choice and change the others as little as needed
      setup = nearestSetup(choice.key, value);
      const moved = state.manifest.choices.filter((c) => c.key !== choice.key && !sameValue(setup.settings[c.key], state.selection[c.key]));
      const kept = choice.options.find((o) => sameValue(o.value, value)).label;
      notice = "No setup was run with that combination. Your choice (" + choice.title.toLowerCase() + ": " + kept + ") is kept, and " +
        moved.map((c) => c.title.toLowerCase() + " was changed to " +
          c.options.find((o) => sameValue(o.value, setup.settings[c.key])).label).join(" and ") + ".";
    }
    $("choice-notice").textContent = notice;
    chooseSetup(setup);
  }

  function setupLine(info) {
    const m = state.manifest;
    $("setup-line").textContent = (m.sample ? "Sample setup: " : "Setup: ") + info.label +
      " (average of " + state.setups[info.id].repeats + " runs)" + (m.sample ? ". The squares are made up." : "");
  }

  // Load a setup's results if needed, then show them. Only the latest choice is applied.
  function chooseSetup(info) {
    const token = ++state.loadToken;
    const previous = state.selection;
    state.selection = Object.assign({}, info.settings);
    syncChoices();
    if (!state.setups[info.id]) $("setup-line").textContent = "Loading results…";
    return loadSetup(info.id).then(() => {
      if (token !== state.loadToken) return;
      $("problem").hidden = true;
      state.setupId = info.id;
      setupLine(info);
      if (state.year === null) setYear(state.manifest.firstYear);
      else { updateText(); draw(); }
      updateSquarePanel();
      $("status").textContent = info.label + ". " + (selectedSquare() >= 0 ? squareText(selectedSquare()) : "");
    }).catch((error) => {
      if (token !== state.loadToken) return;
      state.selection = previous;   // stay on what is on the map
      syncChoices();
      const shown = state.manifest.setups.find((s) => s.id === state.setupId);
      fail(error.message + ". The map still shows the earlier setup.");
      if (shown) setupLine(shown);
    });
  }

  // ---- setup of the page ----------------------------------------------------------------------

  function fail(message) {
    const box = $("problem");
    box.textContent = message;
    box.hidden = false;
    if (!state.setupId) $("setup-line").textContent = "";
  }

  function pointerSquare(event) {
    const g = state.grid, rect = $("map").getBoundingClientRect();
    const c = Math.floor((event.clientX - rect.left) / g.cell), r = Math.floor((event.clientY - rect.top) / g.cell);
    return c >= 0 && c < g.nCols && r >= 0 && r < g.nRows ? r * g.nCols + c : -1;
  }

  function boot() {
    const m = state.manifest;
    m.choices = m.choices || [];
    document.title = m.title + (m.sample ? " (sample results)" : "");
    $("title").textContent = m.title;
    $("intro").textContent = "Brown share in each square, " + m.firstYear + " to " + m.lastYear + ".";
    if (m.sample) {
      $("sample-banner").hidden = false;
      $("sample-banner-text").textContent =
        "These come from a tiny example: " + state.squares.ids.length + " made-up squares in a row, with " +
        "a few repeats of each setup. They are not real hares or real places. The real results will replace them.";
    }
    const frac = (m.today - m.firstYear) / (m.lastYear - m.firstYear);
    $("timeline").style.setProperty("--today-frac", frac);
    $("today-label").textContent = "Today " + m.today;
    $("first-label").textContent = m.firstYear;
    $("last-label").textContent = m.lastYear;
    const slider = $("slider");
    slider.min = m.firstYear; slider.max = m.lastYear;

    buildGrid();
    sizeCanvas();
    recordIndex = indexRecords();
    buildRecordsBox();

    const select = $("square-select");
    state.squares.ids.forEach((id, s) => {
      const option = document.createElement("option");
      option.value = String(s); option.textContent = (m.sample ? "Sample " : "") + id;
      select.appendChild(option);
    });
    select.addEventListener("change", () => setPinned(select.value === "" ? -1 : state.grid.cellOf[Number(select.value)]));

    slider.addEventListener("input", () => setYear(Number(slider.value)));
    $("play").addEventListener("click", () => (state.playing ? stop() : start()));
    const canvas = $("map");
    canvas.addEventListener("pointermove", (e) => { state.hover = pointerSquare(e); updateText(); draw(); });
    canvas.addEventListener("pointerdown", (e) => {
      const cell = pointerSquare(e);
      if (e.pointerType !== "mouse") state.hover = -1;
      if (cell < 0 || state.grid.at[cell] < 0) return;   // a click between squares changes nothing
      setPinned(cell === state.pinned ? -1 : cell);       // click or tap the same square again to clear
    });
    canvas.addEventListener("pointerleave", () => { state.hover = -1; updateText(); draw(); });
    canvas.addEventListener("keydown", (e) => {
      const move = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] }[e.key];
      if (move) { e.preventDefault(); state.hover = -1; moveSelection(move[0], move[1]); }
      else if (e.key === "Escape" && state.pinned >= 0) { e.preventDefault(); setPinned(-1); }
    });
    let size = $("map-panel").clientWidth + "x" + window.innerHeight;
    window.addEventListener("resize", () => {
      const now = $("map-panel").clientWidth + "x" + window.innerHeight;
      if (now === size) return;
      size = now;
      sizeCanvas(); draw(); updateSquareCharts();
    });

    // The buttons start on the default setup and are built before its results arrive.
    const first = m.setups.find((s) => s.id === m.default) || m.setups[0];
    state.selection = Object.assign({}, first.settings);
    buildChoices();
    chooseSetup(first);
  }

  window.HareMap = {
    manifest(m) { state.manifest = m; },
    squares(s) { state.squares = s; },
    records(r) { state.records = r; },
    setup: addSetup,
    spread: addSpread,
    start() {
      if (!state.manifest || !state.squares) {
        document.addEventListener("DOMContentLoaded", () => fail("The data files did not load."));
        return;
      }
      boot();
    },
  };

  // Painted at once from the same colour table, so the legend can never disagree with the map.
  document.addEventListener("DOMContentLoaded", () => {
    $("no-hares-swatch").style.background = NO_HARES;
    $("legend-bar").style.background = "linear-gradient(to right," +
      STOPS.map(([t, c]) => "rgb(" + c.join(",") + ") " + t * 100 + "%").join(",") + ")";
  });
})();
