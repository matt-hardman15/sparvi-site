// A plain HTML table with class "sortable": select a column heading to sort by it, again to reverse. For generated
// pages that load no chart library (the college football players index). A cell sorts on its data-k attribute where it
// has one (a position's place in the depth order, a window's year), otherwise on its text; numbers inside text compare
// as numbers. The sort is stable, so sorting by school and then by position gives each position in school order.
(function () {
  "use strict";
  // One collator for every comparison: String.localeCompare with options builds one a call, which made a sort of the
  // portal list's 4,000 rows take about a second.
  var order = new Intl.Collator("en", { numeric: true, sensitivity: "base" });
  document.querySelectorAll("table.sortable").forEach(function (table) {
    var body = table.tBodies[0];
    var heads = Array.prototype.slice.call(table.querySelectorAll("thead th"));
    function key(row, i) {
      var c = row.cells[i];
      return c.getAttribute("data-k") || c.textContent.trim();
    }
    function sortBy(th, i) {
      var dir = th.getAttribute("aria-sort") === "ascending" ? -1 : 1;
      // Each row's key is read once, not at every comparison (PORTAL-INDEX-PHONE: 3,000 rows are about 70,000 reads otherwise).
      var rows = Array.prototype.map.call(body.rows, function (r, n) { return { r: r, k: key(r, i), n: n }; });
      rows.sort(function (a, b) {
        return dir * order.compare(a.k, b.k) || a.n - b.n;
      });
      var frag = document.createDocumentFragment();
      rows.forEach(function (x) { frag.appendChild(x.r); });
      body.appendChild(frag);
      heads.forEach(function (h) { h.removeAttribute("aria-sort"); h.classList.remove("sorted", "asc"); });
      th.setAttribute("aria-sort", dir === 1 ? "ascending" : "descending");
      th.classList.add("sorted");
      if (dir === 1) th.classList.add("asc");
      table.dispatchEvent(new Event("sorted"));        // a page that draws only some of its rows chooses them again
    }
    heads.forEach(function (th, i) {
      th.tabIndex = 0;
      th.setAttribute("role", "columnheader");
      th.addEventListener("click", function () { sortBy(th, i); });
      th.addEventListener("keydown", function (ev) {
        if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); sortBy(th, i); }
      });
    });
  });
})();
