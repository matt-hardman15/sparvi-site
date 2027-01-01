// The transfer portal's one list (/cfb/players/, PORTAL-HOME): filters over the table the page already holds, and a
// tick beside each current player to compare two or three. The page loads no chart library, so this stands alone.
// Without it the page is the whole table, sortable or not. A row says what it is: data-side (o offense, d defense,
// k kicking), data-cur (in the newest window), data-path (his page) and its cells. Typed text is never put in the
// address; the other choices are, so a filtered list can be linked. The page holds the newest window's rows; the
// table's data-earlier names the page that lists earlier windows, and its rows are fetched and added the first time
// "Every window" is chosen (PORTAL-INDEX-WEIGHT). Of the rows that pass the filters, the first STEP in the table's order
// are drawn and the rest carry the class "later" until asked for (PORTAL-INDEX-PHONE): `hidden` still means filtered out.
(function () {
  "use strict";
  var table = document.getElementById("players"), box = document.getElementById("pf"), bar = document.getElementById("cmp");
  if (!table || !box || !bar) return;
  var body = table.tBodies[0], rows = Array.prototype.slice.call(body.rows);
  var STEP = 200, limit = STEP;
  var NAMES = { o: "Offense", d: "Defense", k: "Kickers and punters" };
  var TOOL = { o: "/cfb/tools/portal-compare.html", d: "/cfb/tools/portal-compare-defense.html" };
  var MAX = 3;
  var q = new URLSearchParams(location.search);
  var st = { side: NAMES[q.get("side")] ? q.get("side") : "", pos: q.get("pos") || "", all: q.get("win") === "all", open: q.get("open") === "1", text: "" };
  var picked = [];
  var earlier = table.getAttribute("data-earlier"), fetched = !earlier, fetching = false, failed = false;
  var cell = function (r, i) { return r.cells[i].textContent.trim(); };
  // What the filters ask of a row, read from its cells once.
  var facts = function (r) {
    return r._f || (r._f = { pos: cell(r, 1), open: cell(r, 5) === "—", text: (cell(r, 0) + " " + cell(r, 2)).toLowerCase() });
  };
  var el = function (tag, attrs, text) {
    var x = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) { x.setAttribute(k, attrs[k]); });
    if (text != null) x.textContent = text;
    return x;
  };
  var labelled = function (text, control) { var l = el("label", {}, text); l.appendChild(control); return l; };

  // ---- a program's portal page: choosing one goes there
  var team = document.getElementById("pf-team");
  if (team) team.addEventListener("change", function () { if (team.value) location.href = team.value; });

  // ---- controls
  var seg = el("div", { "class": "seg", role: "group", "aria-label": "Side of the ball" });
  var sides = [""].concat(Object.keys(NAMES).filter(function (s) { return rows.some(function (r) { return r.dataset.side === s; }); }));
  sides.forEach(function (s) {
    var b = el("button", { type: "button", "data-side": s }, s ? NAMES[s] : "All");
    b.addEventListener("click", function () { st.side = s; st.pos = ""; draw(); });
    seg.appendChild(b);
  });
  var pos = el("select", { id: "pf-pos" });
  pos.addEventListener("change", function () { st.pos = pos.value; draw(); });
  var win = el("select", { id: "pf-win" });
  var newest = rows.filter(function (r) { return r.dataset.cur === "1"; })[0];
  var windows = [["", newest ? cell(newest, 4) : "Newest window"]];
  if (earlier || rows.some(function (r) { return r.dataset.cur !== "1"; })) windows.push(["all", "Every window"]);
  else st.all = false;
  windows.forEach(function (o) { win.appendChild(el("option", { value: o[0] }, o[1])); });
  win.addEventListener("change", function () { st.all = win.value === "all"; draw(); });
  // Earlier windows' rows, from their own page, once. They go in at the end and the table is sorted again as it stands.
  function fetchEarlier() {
    if (fetched || fetching) return;
    fetching = true; failed = false;
    fetch(earlier).then(function (r) { if (!r.ok) throw new Error(r.status); return r.text(); }).then(function (html) {
      var more = new DOMParser().parseFromString(html, "text/html").querySelectorAll("#players tbody tr");
      var frag = document.createDocumentFragment();
      Array.prototype.forEach.call(more, function (r) { r = document.importNode(r, true); frag.appendChild(r); rows.push(r); });
      table.tBodies[0].appendChild(frag);
      var th = table.querySelector("thead th[aria-sort]");
      if (th) {       // sort-table.js sorts ascending from no aria-sort and descending from "ascending"
        if (th.getAttribute("aria-sort") === "descending") th.setAttribute("aria-sort", "ascending"); else th.removeAttribute("aria-sort");
        th.click();
      }
      fetched = true; fetching = false;
      draw(true);
    }).catch(function () { fetching = false; failed = true; draw(true); });
  }
  var open = el("input", { type: "checkbox", id: "pf-open" });
  open.addEventListener("change", function () { st.open = open.checked; draw(); });
  var find = el("input", { type: "search", id: "pf-q", placeholder: "Player or school", autocomplete: "off" });
  find.addEventListener("input", function () { st.text = find.value.trim().toLowerCase(); if (top) top.value = find.value; draw(); });
  // The same search under the title (the list is far down a phone): it filters as it is typed and Enter goes to the list.
  var jump = document.getElementById("pf-jump"), top = null;
  if (jump) {
    top = el("input", { type: "search", id: "pf-q-top", placeholder: "Player or school", autocomplete: "off", enterkeyhint: "search" });
    top.addEventListener("input", function () { find.value = top.value; st.text = top.value.trim().toLowerCase(); draw(); });
    top.addEventListener("keydown", function (ev) {
      if (ev.key !== "Enter") return;
      ev.preventDefault(); top.blur();
      box.scrollIntoView();
    });
    jump.insertBefore(labelled("Find a player", top), jump.firstChild);
  }
  var count = el("p", { "class": "caption", id: "pf-count", "aria-live": "polite" });
  [seg, labelled("Position", pos), labelled("Window", win), labelled("Search", find)].forEach(function (x) { box.appendChild(x); });
  var only = el("label", { "class": "check" });
  only.appendChild(open);
  only.appendChild(document.createTextNode(" Not committed only"));
  box.appendChild(only);
  box.parentNode.insertBefore(count, box.nextSibling);
  var more = el("p", { "class": "pager", id: "pf-more" });
  var wrap = table.parentNode;
  wrap.parentNode.insertBefore(more, wrap.nextSibling);

  // ---- compare: a tick on each current player who has a comparison (the offense and the defense; kickers have none, and an offensive lineman's row says data-cmp="0")
  // A row gets its tick when it is first drawn.
  function tick(r) {
    if (r._tick) return;
    r._tick = true;
    if (r.dataset.cur !== "1" || !TOOL[r.dataset.side] || r.dataset.cmp === "0") return;
    var c = el("input", { type: "checkbox", "class": "cmp", "aria-label": "Compare " + cell(r, 0) });
    c.addEventListener("change", function () {
      var i = picked.indexOf(r);
      if (c.checked && i < 0) picked.push(r); else if (!c.checked && i >= 0) picked.splice(i, 1);
      drawBar();
    });
    r.cells[0].insertBefore(c, r.cells[0].firstChild);
  }
  function drawBar() {
    bar.textContent = "";
    if (!picked.length) {
      bar.appendChild(document.createTextNode("Tick two or three players on the same side of the ball to compare them."));
      return;
    }
    var mixed = picked.some(function (r) { return r.dataset.side !== picked[0].dataset.side; });
    var names = picked.map(function (r) { return cell(r, 0); }).join(", ");
    bar.appendChild(el("span", {}, "To compare: " + names + ". "));
    if (mixed) bar.appendChild(el("span", { id: "cmp-why" }, "Offense is compared with offense and defenders with defenders: the two are measured differently. "));
    else if (picked.length > MAX) bar.appendChild(el("span", { id: "cmp-why" }, "Three at most. "));
    else if (picked.length < 2) bar.appendChild(el("span", { id: "cmp-why" }, "Tick one or two more. "));
    else {
      bar.appendChild(el("a", { id: "cmp-go", "class": "btn", href: TOOL[picked[0].dataset.side] + "?p=" + picked.map(function (r) { return r.dataset.path; }).join(",") },
        "Compare these " + picked.length));
      bar.appendChild(document.createTextNode(" "));
    }
    var clear = el("button", { type: "button", id: "cmp-clear" }, "Clear");
    clear.addEventListener("click", function () {
      picked.forEach(function (r) { r.querySelector("input.cmp").checked = false; });
      picked = [];
      drawBar();
    });
    bar.appendChild(clear);
  }

  // ---- the rows drawn: the first `limit` that pass the filters, in the table's order
  function page() {
    var n = 0, all = 0;
    Array.prototype.forEach.call(body.rows, function (r) {
      if (r.hidden) { if (r._later) { r._later = false; r.classList.remove("later"); } return; }
      all += 1;
      var later = n >= limit;
      if (!later) { n += 1; tick(r); }
      if (later !== !!r._later) { r._later = later; r.classList.toggle("later", later); }
    });
    more.textContent = "";
    more.hidden = all <= n;
    if (all > n) {
      more.appendChild(el("span", {}, "The first " + n.toLocaleString("en-US") + " of " + all.toLocaleString("en-US") + " are listed. "));
      var next = el("button", { type: "button", id: "pf-next" }, "Show " + Math.min(STEP, all - n).toLocaleString("en-US") + " more");
      next.addEventListener("click", function () { limit += STEP; page(); });
      var every = el("button", { type: "button", id: "pf-all" }, "Show all " + all.toLocaleString("en-US"));
      every.addEventListener("click", function () { limit = Infinity; page(); });
      more.appendChild(next);
      more.appendChild(every);
    }
    table.classList.add("ready");
  }
  table.addEventListener("sorted", page);

  // ---- the list (a new choice starts again at the first STEP rows; `keep` is for rows added to the choice as it stands)
  function draw(keep) {
    if (!keep) limit = STEP;
    Array.prototype.forEach.call(seg.children, function (b) { b.classList.toggle("on", b.getAttribute("data-side") === st.side); });
    if (st.all && !fetched && !failed) fetchEarlier();
    var inSide = rows.filter(function (r) { return (!st.side || r.dataset.side === st.side) && (st.all || r.dataset.cur === "1"); });
    inSide.forEach(function (r) { r._in = true; });
    var seen = {};
    inSide.forEach(function (r) { var p = facts(r).pos; if (!(p in seen)) seen[p] = r.cells[1].getAttribute("data-k"); });
    var opts = Object.keys(seen).sort(function (a, b) { return seen[a] < seen[b] ? -1 : 1; });
    if (opts.indexOf(st.pos) < 0) st.pos = "";
    pos.textContent = "";
    pos.appendChild(el("option", { value: "" }, "Every position"));
    opts.forEach(function (p) { pos.appendChild(el("option", { value: p }, p)); });
    pos.value = st.pos;
    win.value = st.all ? "all" : "";
    open.checked = st.open;
    var n = 0;
    rows.forEach(function (r) {
      var f = facts(r);
      var show = r._in === true && (!st.pos || f.pos === st.pos) && (!st.open || f.open) && (!st.text || f.text.indexOf(st.text) >= 0);
      r._in = false;
      if (r.hidden === show) r.hidden = !show;
      n += show ? 1 : 0;
    });
    page();
    count.textContent = "Showing " + n.toLocaleString("en-US") + " of " + rows.length.toLocaleString("en-US") + " players."
      + (st.all && fetching ? " Adding the earlier windows." : "");
    if (st.all && failed) {
      count.appendChild(document.createTextNode(" The earlier windows did not load: "));
      count.appendChild(el("a", { href: earlier }, "their list is here"));
      count.appendChild(document.createTextNode("."));
    }
    var u = new URLSearchParams();
    if (st.side) u.set("side", st.side);
    if (st.pos) u.set("pos", st.pos);
    if (st.all) u.set("win", "all");
    if (st.open) u.set("open", "1");
    new URLSearchParams(location.search).forEach(function (v, k) { if (k.indexOf("utm_") === 0) u.set(k, v); });
    history.replaceState(null, "", location.pathname + (u.toString() ? "?" + u : "") + location.hash);
  }
  draw();
  drawBar();
})();
