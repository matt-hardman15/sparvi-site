// The list of programs (/cfb/portal/): a search over it, first under the title (PORTAL-HUB-PHONE). What is typed stays in
// the page: it is never put in the address and never recorded.
(function () {
  var box = document.getElementById("pg-find"), table = document.getElementById("programs");
  if (!box || !table) return;
  var rows = [].slice.call(table.tBodies[0].rows).map(function (r) {
    return { r: r, name: r.cells[0].textContent.trim().toLowerCase(), text: (r.cells[0].textContent + " " + r.cells[1].textContent).toLowerCase(), a: r.querySelector("a") };
  });
  var q = document.createElement("input");
  q.type = "search"; q.id = "pg-q"; q.placeholder = "Program or conference"; q.autocomplete = "off";
  q.setAttribute("enterkeyhint", "go");
  var label = document.createElement("label");
  label.appendChild(document.createTextNode("Find a program")); label.appendChild(q);
  var count = document.createElement("p");
  count.className = "caption"; count.id = "pg-count"; count.setAttribute("aria-live", "polite");
  box.appendChild(label);
  box.parentNode.insertBefore(count, box.nextSibling);
  var shown = function () { return rows.filter(function (x) { return !x.r.hidden; }); };
  q.addEventListener("input", function () {
    var t = q.value.trim().toLowerCase();
    rows.forEach(function (x) { x.r.hidden = !!t && x.text.indexOf(t) < 0; });
    var n = shown().length;
    count.textContent = !t ? "" : n ? n + " of " + rows.length + " programs" : "No program matches.";
  });
  // Enter opens the program when one is left or one has exactly the name typed ("Alabama" also finds South Alabama); with more, it goes to the list.
  q.addEventListener("keydown", function (ev) {
    if (ev.key !== "Enter") return;
    ev.preventDefault();
    var s = shown(), t = q.value.trim().toLowerCase();
    var exact = s.filter(function (x) { return x.name === t; });
    if (s.length !== 1 && exact.length === 1) s = exact;
    if (s.length === 1 && s[0].a) { location.href = s[0].a.href; return; }
    q.blur(); table.scrollIntoView();
  });
})();
