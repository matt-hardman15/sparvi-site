/* Sparvi shared components. Plain JS on top of d3 + Observable Plot (both self-hosted). */
(function () {
  const S = {};
  const cache = new Map();

  S.load = (path) => {
    if (!cache.has(path)) cache.set(path, fetch(path).then((r) => {
      if (!r.ok) throw new Error(`${path}: ${r.status}`);
      return r.json();
    }));
    return cache.get(path);
  };

  // ---- formatting -------------------------------------------------------
  const dash = "—";
  S.fmt = {
    pct: (v, d = 1) => (v == null ? dash : (100 * v).toFixed(d) + "%"),
    num: (v, d = 1) => (v == null ? dash : (+v).toFixed(d)),
    int: (v) => (v == null ? dash : Math.round(v).toLocaleString()),
    woba: (v) => (v == null ? dash : (+v).toFixed(3).replace(/^0/, "")),
    signed: (v, d = 1) => (v == null ? dash : (v > 0 ? "+" : "") + (+v).toFixed(d)),
    pts: (v) => (v == null ? dash : (v > 0 ? "+" : "") + (100 * v).toFixed(1)),
    // AP-style date from YYYY-MM-DD, matching the prose: "Nov. 17", "June 5", "Sept. 30".
    apDate: (iso) => {
      if (!iso) return dash;
      const [, m, d] = iso.split("-").map(Number);
      return ["Jan.", "Feb.", "March", "April", "May", "June", "July", "Aug.", "Sept.", "Oct.", "Nov.", "Dec."][m - 1] + " " + d;
    },
  };

  // Diverging scale: blue (worse) -> gray (average) -> orange (better). Domain 0-100 percentile.
  const div = d3.scaleLinear().domain([0, 50, 100]).range(["#2a78d6", "#d9d8d3", "#eb6834"]).interpolate(d3.interpolateLab).clamp(true);
  S.pctColor = (p) => (p == null ? "transparent" : div(p));
  // Stuff+ style scale (100 = average, 10 = 1 SD) mapped onto the same diverging ramp.
  S.plusColor = (v) => (v == null ? "transparent" : div(50 + (v - 100) * 2.5));
  S.textOn = (bg) => { const c = d3.lab(bg); return c.l < 62 ? "#fff" : "#16181d"; };

  S.corr = (rows, x, y) => {
    const d = rows.filter((r) => r[x] != null && r[y] != null);
    const mx = d3.mean(d, (r) => r[x]), my = d3.mean(d, (r) => r[y]);
    let sxy = 0, sxx = 0, syy = 0;
    d.forEach((r) => { const a = r[x] - mx, b = r[y] - my; sxy += a * b; sxx += a * a; syy += b * b; });
    return sxy / Math.sqrt(sxx * syy);
  };
  S.params = () => Object.fromEntries(new URLSearchParams(location.search));
  S.el = (tag, attrs = {}, ...kids) => {
    kids = kids.flat().filter((k) => k != null && k !== false);
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") n.className = v; else if (k === "html") n.innerHTML = v;
      else if (k.startsWith("on")) n.addEventListener(k.slice(2), v); else if (v != null) n.setAttribute(k, v);
    }
    kids.flat().forEach((k) => k != null && n.append(k.nodeType ? k : document.createTextNode(k)));
    return n;
  };

  // ---- controls ---------------------------------------------------------
  S.select = (label, options, value, onchange) => {
    const sel = S.el("select", { onchange: (e) => onchange(e.target.value) },
      options.map(([v, t]) => S.el("option", { value: v, ...(String(v) === String(value) ? { selected: "" } : {}) }, t)));
    return S.el("label", {}, label, sel);
  };
  // Pass the current value when controls are rebuilt, or the box shows empty while the filter still applies.
  S.search = (label, placeholder, onchange, value = "") =>
    S.el("label", {}, label, S.el("input", { type: "search", placeholder, value: value || null, oninput: (e) => onchange(e.target.value.trim().toLowerCase()) }));
  // value null = empty box showing `placeholder`; clearing the box calls onchange(null) ("use the default").
  S.number = (label, value, step, onchange, placeholder) =>
    S.el("label", {}, label, S.el("input", {
      type: "number", value: value ?? null, step, min: 0, placeholder, style: "width:6.5rem",
      onchange: (e) => onchange(e.target.value === "" ? null : +e.target.value),
    }));
  S.seg = (options, value, onchange) => {
    const wrap = S.el("div", { class: "seg" });
    options.forEach(([v, t]) => {
      const b = S.el("button", { type: "button", class: v === value ? "on" : "" , onclick: () => {
        wrap.querySelectorAll("button").forEach((x) => x.classList.remove("on")); b.classList.add("on"); onchange(v);
      } }, t);
      wrap.append(b);
    });
    return wrap;
  };

  // ---- pitcher roles -------------------------------------------------------
  // Segmented All · Starters · Relievers. Swing pitchers always show under All, and get their own
  // button only when the current filters leave some (opts.swing > 0) or Swing is already selected.
  S.ROLES = { all: "All", SP: "Starters", RP: "Relievers", Swing: "Swing" };
  S.roleFilter = (value, onchange, opts = {}) => {
    const keys = ["all", "SP", "RP"].concat((opts.swing > 0 || value === "Swing") ? ["Swing"] : []);
    return S.el("label", {}, "Role", S.seg(keys.map((k) => [k, S.ROLES[k]]), value, onchange));
  };
  // Role-aware pitch minimum: an explicit override applies to everyone; otherwise each pitcher is held
  // to his own role's minimum from meta.qualifiers[level][role], prorated by `factor` (the share of
  // the schedule played by the selected date; see S.prorate) and never below 25.
  const QFLOOR = 25;
  const qmin = (q, factor) => Math.max(QFLOOR, Math.round(q * factor));
  S.qualifies = (quals, level, override, pitches, role, factor = 1) =>
    pitches != null && pitches >= (override ?? qmin(quals[level][role] ?? quals[level].SP, factor));
  S.qualifierText = (quals, level, override, role, factor = 1) => {
    if (override != null) return `${override}+ pitches`;
    const q = quals[level], pro = factor < 1 ? ", prorated to games played" : "";
    if (role !== "all") return `${qmin(q[role], factor)}+ pitches (${S.ROLES[role].toLowerCase()} minimum${pro})`;
    return `${qmin(q.SP, factor)}+ pitches for starters, ${qmin(q.RP, factor)}+ for relievers and swingmen${pro}`;
  };
  // Share of the full schedule played in a window as of snapshot i (1 at season's end).
  // A Triple-A number translated to MLB (translation_fits.json), or null when the line is too small or the metric has
  // no translation at that size. `n` is the line's PA (batters faced for pitchers).
  //   150+        the published line: intercept + slope * value, with one band for everyone
  //   50 to 149   the small-sample line (aaa_translation 2.0.0): the value is first pulled toward the Triple-A average
  //               by its reliability n / (n + k), and the band widens as n shrinks
  S.translate = (F, side, key, value, n) => {
    if (value == null || n == null) return null;
    const big = F[side]?.[key], sm = F.small?.[side]?.[key];
    if (n >= F.min_aaa) {
      if (!big) return null;
      const t = big.intercept + big.slope * value;
      return { t, lo: t + big.band[0], hi: t + big.band[1], small: false };
    }
    if (!sm || n < F.small.min_pa) return null;
    const r = n / (n + sm.k), t = sm.intercept + sm.slope * (sm.mean + r * (value - sm.mean));
    const half = F.small.z80 * Math.sqrt(sm.base + sm.slope * sm.slope * sm.talent * (1 - r));
    return { t, lo: t - half, hi: t + half, small: true };
  };
  S.translateMin = (F) => F.small ? F.small.min_pa : F.min_aaa;

  S.prorate = (meta, level, i, win = "std") => {
    const c = meta.snapshots[level], g = (win === "std" ? c.team_games : c.team_games_last)[i];
    return Math.min(1, g / c.full_season_games);
  };

  // ---- scales ------------------------------------------------------------------
  // What 100 (or a percentile) is measured against, in one place so every table says it the same way.
  // Every "+" grade (Stuff+, Location+, Pitching+, RV+) is on the MLB scale at every level: 100 and the
  // 10-point SD come from qualified MLB pitchers of the season before (meta.scale_reference). There is no
  // Triple-A "+" scale. RV+ uses that MLB ruler on results against the pitcher's own level's hitters.
  S.SCALES = {
    mlb: (ref) => `MLB scale: 100 = the average qualified MLB pitcher of ${ref}, 10 points = 1 standard deviation` ,
    mlbAaa: (ref) => `MLB scale, also for Triple-A pitchers: 100 = the average qualified MLB pitcher of ${ref} (not the Triple-A average), 10 points = 1 standard deviation`,
    rv: (ref, level) => `MLB scale for the size of a point (100 and the 10-point SD are ${ref} qualified MLB pitchers' run value per 100 pitches), but the results came against ${level === "AAA" ? "Triple-A" : "MLB"} hitters` +
      (level === "AAA" ? ", so a Triple-A RV+ can't be compared with an MLB RV+ or with the grades beside it" : ""),
    aaaPct: (pool) => `Triple-A scale: shaded by percentile among qualified Triple-A ${pool} on the selected date (higher is better)`,
    translated: "MLB scale (translated): the typical major-league value for a Triple-A line like this one",
    raw: "Raw value, no scale",
  };
  // Pitch-weighted league mean of a field over rows (for "the Triple-A average on this scale is 91").
  S.leagueMean = (rows, key, weight = "pitches") => {
    let s = 0, w = 0;
    for (const r of rows) if (r[key] != null && r[weight] > 0) { s += r[key] * r[weight]; w += r[weight]; }
    return w ? s / w : null;
  };

  // ---- snapshots + date slider --------------------------------------------------
  // Snapshot files are columnar: {dates, fields, players: [{id, name, series: {std|last30: {field: [..]}}}]}.
  S.WINDOWS = { std: "Season to date", last30: "Last 30 days" };
  S.snapIndex = (dates, iso) => { let i = -1; dates.forEach((d, k) => { if (d <= iso) i = k; }); return i; };
  // Rows at snapshot i: one object per player with every field's value on that date. A player is
  // included only if `present` (a field name) has a value then, i.e. he had appeared by that date.
  S.snapRows = (file, win, i, present, extra = {}) => {
    const out = [];
    for (const p of file.players || file.pitches) {
      const s = win ? p.series[win] : p.series;
      if (!s || s[present] == null || s[present][i] == null) continue;
      const r = { id: p.id, name: p.name, ...(p.static || {}), ...(p.pt ? { pt: p.pt, group: p.group } : {}) };
      for (const f of file.fields) r[f] = s[f] ? s[f][i] : null;
      out.push(Object.assign(r, extra[p.id] || {}));
    }
    return out;
  };
  // League snapshot files are split by window; the trailing-window file loads only when asked for.
  S.loadSnap = (stem, win = "std") => S.load(`/data/baseball/${stem}${win === "last30" ? "_last30" : ""}.json`);
  S.dateLabel = (iso) => new Date(iso + "T12:00:00").toLocaleDateString("en-US", { month: "short", day: "numeric" });
  S.asOfMark = (iso) => Plot.ruleX([new Date(iso + "T12:00:00")], { stroke: "#0f5257", strokeWidth: 1.5, strokeDasharray: "4,3" });
  // Range input over snapshot dates (or NFL weeks) with step buttons and play. Keyboard: the slider
  // takes arrow keys/Home/End natively; buttons are real buttons. Returns {el, set(i)}; onchange(i) on
  // every move. opts.label(i) sets the readout (default "Through <date>"), opts.aria the slider's name.
  S.dateSlider = (dates, value, onchange, opts = {}) => {
    let i = Math.max(0, Math.min(dates.length - 1, value)), timer = null;
    const label = S.el("span", { class: "ds-label", "aria-live": "polite" });
    const range = S.el("input", { type: "range", min: 0, max: dates.length - 1, step: 1, value: i,
      "aria-label": opts.aria || "Snapshot date", oninput: (e) => go(+e.target.value) });
    const btn = (txt, aria, fn) => S.el("button", { type: "button", class: "ds-btn", "aria-label": aria, onclick: fn }, txt);
    const prev = btn("◀", "Previous week", () => { stop(); go(i - 1); });
    const next = btn("▶", "Next week", () => { stop(); go(i + 1); });
    const play = btn("▶ Play", "Play through the season", () => (timer ? stop() : start()));
    function render() {
      range.value = i; label.textContent = opts.label ? opts.label(i) : `Through ${S.dateLabel(dates[i])}`;
      range.setAttribute("aria-valuetext", label.textContent);
      prev.disabled = i === 0; next.disabled = i === dates.length - 1;
    }
    function go(k) { k = Math.max(0, Math.min(dates.length - 1, k)); if (k === i) { render(); return; } i = k; render(); onchange(i); }
    function stop() { if (timer) { clearInterval(timer); timer = null; } play.textContent = "▶ Play"; play.setAttribute("aria-pressed", "false"); }
    function start() {
      if (i === dates.length - 1) go(0);
      play.textContent = "❚❚ Pause"; play.setAttribute("aria-pressed", "true");
      timer = setInterval(() => { if (i >= dates.length - 1) stop(); else go(i + 1); }, 600);
    }
    render();
    const el = S.el("div", { class: "date-slider", role: "group", "aria-label": "Date" }, label, S.el("div", { class: "ds-row" }, prev, range, next, play));
    return { el, set: (k) => { stop(); go(k); }, get: () => i, stop };
  };
  S.roleTag = (role, g, gs) => (role ? `${role} · ${g} G, ${gs} GS` : "");

  // ---- URL state --------------------------------------------------------------
  // Shareable views: read ?key=value, and write back with replaceState (no history spam).
  // Values equal to the view's default are dropped so URLs stay short.
  S.urlState = {
    get: (key, fallback) => new URLSearchParams(location.search).get(key) ?? fallback,
    set: (obj, defaults = {}) => {
      const u = new URL(location.href);
      for (const [k, v] of Object.entries(obj)) {
        if (v == null || v === "" || v === defaults[k]) u.searchParams.delete(k); else u.searchParams.set(k, v);
      }
      history.replaceState(null, "", u.pathname + (u.searchParams.toString() ? "?" + u.searchParams : "") + u.hash);
    },
  };

  // ---- sortable, paged table ---------------------------------------------
  // columns: [{key, label, fmt, align:'l', heat:'pct'|'plus', html:(row)=>string, sortKey, csv:(row)=>value}]
  // csv: a file name (or a function giving one) adds a "Download CSV" button: every row in the current sort, not just
  // the page, as the table shows them (a column's `csv` gives the cell instead, e.g. a bare number).
  // print: true adds a "Print" button, and printing (the button or the browser's own) lays out every row.
  // A column with tool: true (a tick box, say) is left out of the download and the printed table.
  S.csvCell = (v) => {
    let t = v == null ? "" : String(v);
    // A cell a spreadsheet would run as a formula is written as text; plain signed numbers are left alone.
    if (/^[=+\-@]/.test(t) && !/^[+\-]?[\d.,]+%?$/.test(t)) t = "'" + t;
    return /[",\n\r]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t;
  };
  // On a phone (HAB-2) every table freezes its columns up to the name (the first left-aligned one, at most two) while the
  // rest scroll. A table given `mobile` (a list of keys) also shows only those columns plus the sorted one there, with
  // the others in a "Columns" chooser. Wider screens are unchanged; the CSV always has every column.
  const NARROW = window.matchMedia("(max-width: 640px)");
  S.table = (host, columns, { sortKey, desc = true, pageSize = 25, csv = null, print = false, mobile = null } = {}) => {
    let rows = [], page = 0, all = false;
    const state = { sortKey, desc };
    const wrap = S.el("div", { class: "s-table-wrap" });
    const table = S.el("table", { class: "s-table" });
    const pager = S.el("div", { class: "pager" });
    const bar = S.el("div", { class: "t-colbar" });
    const picked = mobile ? new Set(mobile) : null;
    wrap.append(table); host.replaceChildren(bar, wrap, pager);
    NARROW.addEventListener("change", () => render());

    function chooser(shown) {
      if (!picked || !NARROW.matches || shown.length >= columns.length) { bar.replaceChildren(); return; }
      const open = bar.querySelector("details")?.open;
      const boxes = columns.map((c) => S.el("label", {},
        S.el("input", { type: "checkbox", ...(shown.includes(c) ? { checked: "" } : {}), ...(c.key === state.sortKey ? { disabled: "" } : {}),
          onchange: (ev) => { if (ev.target.checked) picked.add(c.key); else picked.delete(c.key); render(); } }), " " + c.label));
      const d = S.el("details", { class: "t-cols" }, S.el("summary", {}, `Columns (${shown.length} of ${columns.length})`), S.el("div", {}, boxes));
      if (open) d.open = true;
      bar.replaceChildren(d);
    }
    function freeze(shown) {
      if (!NARROW.matches) return;
      const name = shown.findIndex((c) => c.align === "l");
      const n = name >= 0 && name < 2 ? name + 1 : 0;
      let left = 0;
      for (let i = 0; i < n; i++) {
        const cells = table.querySelectorAll(`tr > :nth-child(${i + 1})`);
        cells.forEach((x) => { x.classList.add("frz"); x.style.left = left + "px"; });
        left += cells[0] ? cells[0].getBoundingClientRect().width : 0;
      }
    }

    function render() {
      const cols = picked && NARROW.matches ? columns.filter((c) => picked.has(c.key) || c.key === state.sortKey) : columns;
      const col = columns.find((c) => c.key === state.sortKey);
      const get = (r) => (col && col.sortVal ? col.sortVal(r) : r[state.sortKey]);
      const sorted = rows.slice().sort((a, b) => {
        const x = get(a), y = get(b);
        if (x == null && y == null) return 0; if (x == null) return 1; if (y == null) return -1;
        return (x < y ? -1 : x > y ? 1 : 0) * (state.desc ? -1 : 1);
      });
      const pages = Math.max(1, Math.ceil(sorted.length / pageSize));
      page = Math.min(page, pages - 1);
      const slice = all ? sorted : sorted.slice(page * pageSize, (page + 1) * pageSize);
      const thead = S.el("thead", {}, S.el("tr", {}, cols.map((c) => S.el("th", {
        class: [c.align === "l" ? "l" : "", c.tool ? "no-print" : "", c.key === state.sortKey ? "sorted" + (state.desc ? "" : " asc") : ""].join(" "),
        title: c.title || "",
        onclick: () => { if (state.sortKey === c.key) state.desc = !state.desc; else { state.sortKey = c.key; state.desc = c.align !== "l"; } render(); },
      }, c.label))));
      const tbody = S.el("tbody", {}, slice.map((r) => S.el("tr", {}, cols.map((c) => {
        const v = r[c.key];
        const td = S.el("td", { class: (c.align === "l" ? "l " : "") + (c.heat ? "heat" : "") + (c.tool ? " no-print" : "") });
        if (c.html) td.innerHTML = c.html(r); else td.textContent = c.fmt ? c.fmt(v, r) : (v ?? "—");
        if (c.heat) {
          const hv = c.heatVal ? c.heatVal(r) : v;
          const bg = c.heat === "plus" ? S.plusColor(hv) : S.pctColor(hv);
          if (hv != null) { td.style.background = bg; td.style.color = S.textOn(bg); }
        }
        return td;
      }))));
      table.replaceChildren(thead, tbody);
      chooser(cols);
      freeze(cols);
      const tools = [
        csv ? S.el("button", { type: "button", class: "t-csv", ...(sorted.length ? {} : { disabled: "" }), onclick: () => download(sorted) }, "Download CSV") : null,
        print ? S.el("button", { type: "button", class: "t-print", ...(sorted.length ? {} : { disabled: "" }), onclick: () => window.print() }, "Print") : null,
      ].filter(Boolean);
      pager.replaceChildren(
        S.el("span", {}, `${sorted.length.toLocaleString()} rows`, tools.length ? S.el("span", { class: "tools" }, tools) : null),
        S.el("span", {},
          S.el("button", { type: "button", ...(page === 0 ? { disabled: "" } : {}), onclick: () => { page--; render(); } }, "‹ Prev"),
          ` ${page + 1} / ${pages} `,
          S.el("button", { type: "button", ...(page >= pages - 1 ? { disabled: "" } : {}), onclick: () => { page++; render(); } }, "Next ›")));
    }
    // The text a cell shows, without markup; the dash that stands for "nothing" on screen is an empty cell in a file.
    const cellText = (c, r) => {
      if (c.csv) return c.csv(r);
      let t;
      if (c.html) { const d = document.createElement("div"); d.innerHTML = c.html(r); t = d.textContent; }
      else t = c.fmt ? c.fmt(r[c.key], r) : r[c.key];
      return t === "—" ? "" : t;
    };
    function download(sorted) {
      const cols = columns.filter((c) => !c.tool);
      const lines = [cols.map((c) => S.csvCell(c.label)), ...sorted.map((r) => cols.map((c) => S.csvCell(cellText(c, r))))];
      // The byte-order mark makes Excel read the file as UTF-8 (names with accents).
      const blob = new Blob(["﻿" + lines.map((l) => l.join(",")).join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
      const a = S.el("a", { href: URL.createObjectURL(blob), download: `${typeof csv === "function" ? csv() : csv}.csv` });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    }
    if (print) {
      window.addEventListener("beforeprint", () => { all = true; render(); });
      window.addEventListener("afterprint", () => { all = false; render(); });
    }
    return { update(r) { rows = r; page = 0; render(); } };
  };

  // ---- responsive Plot ----------------------------------------------------
  // One ResizeObserver per host; calling S.plot again on the same host swaps in the new chart
  // function instead of stacking another observer that would redraw a stale chart on resize.
  S.plot = (host, make) => {
    host._sparviMake = make;
    const draw = () => {
      const w = Math.max(280, host.clientWidth || 640);
      host.replaceChildren(host._sparviMake(w));
    };
    draw();
    // Screen readers: the chart is a figure described by the first caption after it in its explorer
    // (captions are rewritten as controls change, so the description stays current).
    if (!host.hasAttribute("role")) {
      host.setAttribute("role", "figure");
      const box = host.closest(".explorer") || host.parentElement;
      const cap = [...box.querySelectorAll(".caption[id]")]
        .find((c) => host.compareDocumentPosition(c) & Node.DOCUMENT_POSITION_FOLLOWING);
      if (cap) host.setAttribute("aria-describedby", cap.id);
      else host.setAttribute("aria-label", "Chart");
    }
    if (!host._sparviObserver) {
      let t, lastW = host.clientWidth;
      host._sparviObserver = new ResizeObserver(() => {
        if (host.clientWidth === lastW) return;  // ignore height-only changes from our own redraw
        lastW = host.clientWidth;
        clearTimeout(t); t = setTimeout(draw, 120);
      });
      host._sparviObserver.observe(host);
    }
    return { redraw: draw };
  };
  // ---- axes that stay put while a date/week slider moves --------------------------------------------
  // A chart behind a slider must keep one scale for the whole season, or points look like they move
  // when only the axis moved. S.stableDomain pools a variable over *every* date of the current view and
  // takes the 2nd-98th percentile (early weeks' tiny samples would otherwise stretch it), padded.
  // S.onScale pins anything beyond the domain to the edge (_x/_y) and marks it (_off) so the chart can
  // draw it as an open circle; tooltips keep the true values.
  S.stableDomain = (vals, { q = [0.02, 0.98], pad = 0.08, include = [] } = {}) => {
    const v = vals.filter(x => x != null && Number.isFinite(x)).sort(d3.ascending);
    if (!v.length) return undefined;
    let lo = d3.quantileSorted(v, q[0]), hi = d3.quantileSorted(v, q[1]);
    for (const x of include) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
    const p = (hi - lo) * pad || Math.abs(hi) * 0.1 || 1;
    return [lo - p, hi + p];
  };
  S.onScale = (rows, xk, yk, xd, yd) => rows.map(d => {
    const cx = xd ? Math.max(xd[0], Math.min(xd[1], d[xk])) : d[xk], cy = yd ? Math.max(yd[0], Math.min(yd[1], d[yk])) : d[yk];
    return { ...d, _x: cx, _y: cy, _off: cx !== d[xk] || cy !== d[yk] };
  });
  // The marks for pinned points: open circles at the edge, so nothing silently drops off the chart.
  S.offScaleDots = (rows, opts = {}) => Plot.dot(rows.filter(d => d._off), { x: "_x", y: "_y", r: 4, stroke: "#8a8b8f", fill: "none", clip: false, ...opts });

  // On a phone-width chart the x-axis label and the last tick share one line; a deeper bottom margin puts the label under the ticks.
  S.plotDefaults = (w) => ({
    width: w, marginLeft: 50, ...(w < 480 ? { marginBottom: 44 } : {}), style: { fontFamily: "Inter, sans-serif", fontSize: "12px", background: "transparent", color: "#4d4f55" },
  });

  // ---- percentile bars ----------------------------------------------------
  // items: [{label, pctl, value}]
  S.pbars = (host, items) => {
    const grid = S.el("div", { class: "pbars" });
    items.forEach((it) => {
      const c = S.pctColor(it.pctl);
      const track = S.el("div", { class: "track" });
      if (it.pctl != null) {
        track.append(S.el("div", { class: "fill", style: `width:${it.pctl}%;background:${c}` }),
          S.el("div", { class: "dot", style: `left:${it.pctl}%;background:${c};color:${S.textOn(c)}` }, String(Math.round(it.pctl))));
      }
      grid.append(S.el("div", { class: "lab" }, it.label), track, S.el("div", { class: "val" }, it.value));
    });
    host.replaceChildren(grid);
  };

  // Baseball player pages are static: /baseball/players/<slug>-<id>/ (PLAN-seo S2). S.slug is the twin of
  // sparvi/urls.py slug(); tests/test_site.py checks they agree on every name in player_urls.json.
  S.slug = (name) => String(name).normalize("NFKD").replace(/\p{M}/gu, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "player";
  S.playerHref = (id, name, qs = "") => `/baseball/players/${S.slug(name)}-${id}/${qs ? "?" + qs : ""}`;
  S.playerLink = (id, name) => `<a href="${S.playerHref(id, name)}">${name ?? id}</a>`;
  // NFL team pages are static, one per team: /nfl/teams/kc/ (query string carries the view state).
  S.nflTeamHref = (id, qs = "") => `/nfl/teams/${String(id).toLowerCase()}/${qs ? "?" + qs : ""}`;
  S.nflTeamLink = (id, label, qs = "") => `<a href="${S.nflTeamHref(id, qs)}">${label ?? id}</a>`;
  // CFB team pages: /cfb/teams/<slug>/, one per team in /data/cfb/teams.json (t = that file's entry).
  S.cfbTeamHref = (t, qs = "") => `/cfb/teams/${t.slug}/${qs ? "?" + qs : ""}`;
  S.cfbTeamLink = (t, label, qs = "") => (t ? `<a href="${S.cfbTeamHref(t, qs)}">${label ?? t.name}</a>` : (label ?? ""));
  // From a portal page, a current FBS program's name goes to its transfer portal page, /cfb/portal/<slug>/ (offense and
  // defense together; site/build/cfb_programs.py). `teams` is the Map of /data/cfb/teams.json by id; a school that has
  // left FBS keeps its team page, and one with no page is plain text.
  S.cfbProgramHref = (t) => `/cfb/portal/${t.slug}/`;
  S.cfbProgramLink = (teams, name, label) => {
    const t = teams.get(name);
    if (!t) return label ?? name;
    teams.lastSeason ??= Math.max(...[...teams.values()].map(x => Math.max(...x.seasons)));
    return t.seasons.includes(teams.lastSeason) ? `<a href="${S.cfbProgramHref(t)}">${label ?? name}</a>` : S.cfbTeamLink(t, label ?? name);
  };
  // CFB player pages: /cfb/players/<path>/, the path a board row carries as `url` (CFB-PLAYER-PAGES). No path, no link.
  S.cfbPlayerHref = (path) => `/cfb/players/${path}/`;
  S.cfbPlayerLink = (path, label) => (path ? `<a href="${S.cfbPlayerHref(path)}">${label}</a>` : label);
  // College basketball team pages: /cbb/teams/<slug>/, one per team in /data/cbb/teams.json.
  S.cbbTeamHref = (slug) => `/cbb/teams/${slug}/`;
  S.cbbTeamLink = (slug, label) => (slug ? `<a href="${S.cbbTeamHref(slug)}">${label}</a>` : label);
  // A team's logo beside its name (LOGOS-1): /assets/logos/<sport>/<page slug>.webp, one per team page, served from the
  // site itself. The same tag site/build/team_logos.py writes into the static rows. Empty alt: the name is beside it.
  S.teamLogo = (sport, slug) => (slug ? `<img class="team-logo" src="/assets/logos/${sport}/${slug}.webp" alt="" width="20" height="20" loading="lazy" decoding="async">` : "");
  // A team's name in an article's or a tool's table (LOGOS-2): its logo, then its link. A team with no page gets its
  // name alone. Baseball has two levels, each with its own folder: "mlb" and "aaa", by the club's code.
  S.cfbTeam = (t, label, qs = "") => S.teamLogo("cfb", t?.slug) + S.cfbTeamLink(t, label, qs);
  S.nflTeam = (id, label, qs = "") => S.teamLogo("nfl", String(id).toLowerCase()) + S.nflTeamLink(id, label, qs);
  S.cbbTeam = (slug, label) => S.teamLogo("cbb", slug) + S.cbbTeamLink(slug, label);
  S.clubLogo = (level, code) => S.teamLogo(level, code ? String(code).toLowerCase() : "");
  // A team's logo as a chart's mark (LOGOS-3): a white disc with a ring and the logo inside. The ring keeps the chart's
  // color (give `ring` the channel the dot's fill had), so a logo never replaces what color meant. For a chart of a few
  // dozen teams, or the few highlighted on a chart of hundreds: hundreds of logos are unreadable, so those stay dots.
  // The disc is a circle, so a chart's dots are still circles to hover and to test.
  S.logoSrc = (sport, slug) => `/assets/logos/${sport}/${slug}.webp`;
  S.logoMarks = (rows, { x, y, src, size = 20, ring = "#8a8b8f", ringWidth = 2.5, opacity, dash, ...rest } = {}) => [
    Plot.dot(rows, { x, y, r: Math.round(size * 0.72), fill: "#fff", fillOpacity: opacity, stroke: ring, strokeWidth: ringWidth,
                     strokeOpacity: opacity, strokeDasharray: dash, ...rest }),
    Plot.image(rows, { x, y, src, width: size, height: size, opacity, ...rest }),
  ];
  // A team's logo beside its row label, on a chart whose rows are teams: at the left edge of the plot's left margin
  // (`margin`: widen marginLeft by about 24 to make the room). The label stays, so the name is still read.
  S.logoAxis = (rows, { y, src, margin, size = 18, ...rest } = {}) =>
    Plot.image(rows, { y, src, frameAnchor: "left", dx: Math.round(size / 2) + 2 - margin, width: size, height: size, clip: false, ...rest });
  // Rank percentile (0-100) of each row's value within rows, higher = better unless lowerBetter.
  S.rankPct = (rows, key, lowerBetter = false) => {
    const v = rows.map((r) => r[key]).filter((x) => x != null).sort(d3.ascending), n = v.length;
    return (x) => (x == null || n < 2 ? null : (() => {
      const below = d3.bisectLeft(v, x), above = n - d3.bisectRight(v, x);
      const p = 100 * (below + (n - below - above - 1) / 2) / (n - 1);
      return lowerBetter ? 100 - p : p;
    })());
  };
  window.Sparvi = S;
})();
