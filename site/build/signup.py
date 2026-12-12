"""The email sign-up form (REV-6), built and switched off. Quarto post-render step, after keep_going.py and before
ads.py. Standard library only.

The switch is site/_signup.yml. With an empty `action` this step writes nothing and takes out anything an earlier run
left, so off always means the bytes the other steps wrote.

With an `action` (the address the email provider's form posts to), one plain HTML form goes on:
  - every team page (`<sport>/teams/<slug>/`), and
  - every tool page (a page in the Tools menu or under `<sport>/tools/`),
directly above the page's "Keep going" block, or at the end of <main> on a page without one. ads.py runs next and puts
a page's last ad unit below the form. Never on a page of an excluded sport (the list ads.py uses: baseball, by folder
or by the data a page reads), never on a noindex page, About, `/me/` or `/status/`.

The form is a form and nothing else: no script, no iframe, no request to the provider until a reader presses the
button, when the browser posts the address they typed to the provider and shows the provider's confirmation page.
The About page must say who receives the address: with the switch on, the build fails unless About's privacy section
names the provider.

Run twice, it writes the same bytes; switched off again, it restores the bytes it found.
"""
from __future__ import annotations

import html
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ads  # noqa: E402

SITE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", SITE.parent / "docs"))
if not OUT.is_absolute():
    OUT = SITE / OUT
CONFIG = SITE / "_signup.yml"
BEGIN, END = "<!-- signup -->", "<!-- /signup -->"
BLOCK = re.compile(re.escape(BEGIN) + ".*?" + re.escape(END) + r"\n?", re.S)
KEEP_GOING = "<!-- keep-going -->"
TEAM = re.compile(r"^(?:nfl|cfb|cbb)/teams/[a-z0-9-]+/index\.html$")
ABOUT = "about.html"


def load_config(path: Path = CONFIG) -> dict:
    cfg = ads.parse(path.read_text(encoding="utf-8"))
    for key in ("action", "provider", "email_field", "heading", "text", "button"):
        cfg.setdefault(key, "")
    cfg.setdefault("exclude_sports", [])
    return cfg


def is_on(cfg: dict) -> bool:
    return bool(str(cfg.get("action") or "").strip())


def check(cfg: dict) -> None:
    if not re.fullmatch(r"https://[a-z0-9.-]+/[A-Za-z0-9/_-]+", str(cfg["action"])):
        raise SystemExit(f"signup: action {cfg['action']!r} is not an https address of a form endpoint")
    if not re.fullmatch(r"[A-Za-z0-9_\[\]-]+", str(cfg["email_field"])):
        raise SystemExit(f"signup: email_field {cfg['email_field']!r} is not a form field name")
    for key in ("provider", "heading", "text", "button"):
        if not str(cfg[key]).strip():
            raise SystemExit(f"signup: `{key}` is empty in site/_signup.yml")


def allowed(rel_path: str, page: str, *, tools: list[str], exclude_sports=()) -> bool:
    if ads.excluded(rel_path, page, exclude_sports) or rel_path.startswith(ads.NEVER):
        return False
    if re.search(r'<meta\s+name="robots"\s+content="[^"]*noindex', page):
        return False
    parts = rel_path.split("/")
    return bool(TEAM.match(rel_path)) or rel_path in tools or (parts[0] in ads.SPORTS and len(parts) == 3 and parts[1] == "tools")


def form(cfg: dict) -> str:
    e = html.escape
    return (f'<aside class="signup" aria-label="Email sign-up"><form action="{e(cfg["action"])}" method="post">'
            f'<p class="signup-title">{e(cfg["heading"])}</p><p>{e(cfg["text"])}</p>'
            f'<div class="signup-row"><label class="visually-hidden" for="signup-email">Email address</label>'
            f'<input type="email" id="signup-email" name="{e(cfg["email_field"])}" required autocomplete="email" placeholder="you@example.com">'
            f'<button type="submit">{e(cfg["button"])}</button></div>'
            f'<p class="signup-note">Sent with {e(cfg["provider"])}. One email a week, and every one has a link to stop them. '
            f'<a href="/about.html#privacy">What happens to your address</a>.</p></form></aside>')


def place(page: str, cfg: dict) -> str:
    kg, end = page.find(KEEP_GOING), page.rfind("</main>")
    if end < 0:
        return page
    at = kg if 0 <= kg < end else end
    return page[:at] + BEGIN + form(cfg) + END + "\n" + page[at:]


def run(out: Path, cfg: dict, tools: list[str]) -> list[str]:
    """Bring every page of `out` to the state the switch asks for; returns the pages that carry the form."""
    on = is_on(cfg)
    if on:
        check(cfg)
    done = []
    for f in sorted(out.rglob("*.html")):
        rel = f.relative_to(out).as_posix()
        with open(f, encoding="utf-8", newline="") as fh:
            had = fh.read()
        page = BLOCK.sub("", had)
        if on and allowed(rel, page, tools=tools, exclude_sports=cfg["exclude_sports"]):
            page = place(page, cfg)
            if BEGIN in page:
                done.append(rel)
        if on and rel == ABOUT:
            i = page.find('id="privacy"')
            privacy = page[i:page.find("</section>", i)] if i >= 0 else ""
            if str(cfg["provider"]) not in privacy:
                raise SystemExit(f"signup: the form is on, but About's privacy section does not name {cfg['provider']}. "
                                 "Say there who receives a reader's email address (site/about.qmd).")
        if page != had:
            with open(f, "w", encoding="utf-8", newline="") as fh:
                fh.write(page)
    return done


def main() -> int:
    cfg = load_config()
    done = run(OUT, cfg, ads.menu())
    print(f"signup: ON: the form on {len(done)} team and tool pages" if is_on(cfg) else "signup: off (site/_signup.yml): no form")
    return 0


if __name__ == "__main__":
    sys.exit(main())
