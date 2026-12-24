"""The Markdown files as GitHub reads them: links, tables and formulas."""
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
PAGES = sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("python/*.md"), *ROOT.glob("matlab/*.md")])


def _prose(page):
    return re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)


def _anchors(page):
    seen, anchors = {}, set()
    for heading in re.findall(r"(?m)^#{1,6} (.+?)\s*$", _prose(page)):
        heading = re.sub(r"<[^>]+>|[`*]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading))
        slug = re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")
        number = seen.get(slug, 0)
        seen[slug] = number + 1
        anchors.add(f"{slug}-{number}" if number else slug)
    return anchors | set(re.findall(r'(?:id|name)="([^"]+)"', _prose(page)))


def test_links_lead_somewhere():
    broken = []
    for page in PAGES:
        text = _prose(page)
        for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
            if link.startswith(("http", "mailto:")):
                continue
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            if not target.exists() or (anchor and target.suffix == ".md" and anchor not in _anchors(target)):
                broken.append(f"{page.name}: {link}")
    assert len(PAGES) > 20 and not broken, broken


def test_every_table_row_has_the_cells_of_its_header():
    """GitHub splits a row at every bar without a backslash, also inside code and formulas."""
    def cells(row):
        return len(re.findall(r"(?<!\\)\|", row.strip()[1:-1])) + 1

    uneven, tables = [], 0
    for page in PAGES:
        lines = _prose(page).split("\n")
        for i, line in enumerate(lines):
            if not re.fullmatch(r"\|(\s*:?-+:?\s*\|)+\s*", line):
                continue
            tables += 1
            last = next((j for j in range(i, len(lines)) if not lines[j].startswith("|")), len(lines))
            uneven += [f"{page.name}: {row[:80]}" for row in lines[i - 1:last] if cells(row) != cells(line)]
    assert tables > 50 and not uneven, uneven


def test_formulas_have_no_angle_brackets():
    r"""GitHub escapes < and > in a formula twice; \lt and \gt pass."""
    formulas = [(page.name, f) for page in PAGES for f in re.findall(r"\$`([^`]*)`\$", _prose(page))]
    assert len(formulas) > 500 and not [x for x in formulas if re.search("[<>]", x[1])]


def test_every_moving_figure_is_drawn_and_shown():
    source = (ROOT / "python" / "scripts" / "make_animations.py").read_text(encoding="utf-8")
    drawn = set(re.findall(r'"(\w+)": \w+', source[source.index("ALL = {"):source.index("def main")]))
    files = {f.stem: f for f in (ROOT / "docs" / "motion").glob("*.gif")}
    shown = {page.name: set(re.findall(r"motion/(\w+)\.gif", page.read_text(encoding="utf-8"))) for page in PAGES}
    assert len(drawn) > 20 and drawn == set(files) == shown.pop("20_motion_figures.md")
    assert drawn == set().union(*(names for page, names in shown.items() if page != "README.md"))
    for name, f in files.items():
        with Image.open(f) as g:
            assert g.n_frames > 10 and g.info["loop"] == 0 and f.stat().st_size < 1e6, name
