"""Check local inline links in the living documentation, including links to the archive.

The dated investigations and reviews retain paths from the commits they describe (D-D82).
Other documents can link into those records, but we don't follow their links recursively.
"""

import re
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

from environments.shared.paths import REPOSITORY_ROOT
from environments.shared.tests.documentation import living_docs


def _prose(path: Path) -> Iterator[tuple[int, str]]:
    """Ignore headings and example links inside fenced code blocks."""
    fence = ""
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.lstrip()
        if fence:
            if stripped.startswith(fence) and not stripped.rstrip().strip(fence[0]):
                fence = ""
        elif match := re.match(r"^`{3,}|^~{3,}", stripped):
            fence = match.group()
        else:
            yield number, line


def _markdown_anchors(path: Path) -> set[str]:
    """Explicit anchors and GitHub-style slugs for the headings used in the docs."""
    anchors: set[str] = set()
    slugs: dict[str, int] = {}
    for _, line in _prose(path):
        anchors.update(re.findall(r'<a id="([^"]+)"', line))
        if heading := re.match(r"#{1,6} +(.+?) *$", line):
            slug = re.sub(r"[^\w\- ]", "", heading.group(1).lower()).replace(" ", "-")
            anchors.add(f"{slug}-{slugs[slug]}" if slug in slugs else slug)
            slugs[slug] = slugs.get(slug, 0) + 1
    return anchors


def _checked_links(root: Path) -> set[tuple[Path, Path]]:
    """Validate each path and Markdown fragment. Return the links between distinct documents."""
    links = set()
    anchors: dict[Path, set[str]] = {}
    for source in living_docs(root):
        for number, line in _prose(source):
            for target in re.findall(r"\]\(([^)\s]+)\)", line):
                url = urlsplit(target)
                if url.scheme or url.netloc or url.path.startswith("/"):
                    continue
                location = f"{source.relative_to(root)}:{number} links to {target}"
                path = (source.parent / unquote(url.path)).resolve() if url.path else source
                assert path.is_relative_to(root) and path.exists(), location
                if url.fragment and path.suffix == ".md":
                    if path not in anchors:
                        anchors[path] = _markdown_anchors(path)
                    assert unquote(url.fragment) in anchors[path], location
                if path != source:
                    links.add((source, path))
    return links


def test_living_docs_links_resolve() -> None:
    links = _checked_links(REPOSITORY_ROOT)
    for page in ("DRIVE_LAYOUT.md", "SPECIES_CATALOG.md"):
        path = REPOSITORY_ROOT / "docs" / page
        assert any(source == path for source, _ in links), f"No links from {page}"
        assert any(target == path for _, target in links), f"No links to {page}"


def test_local_link_checks_report_broken_paths_and_fragments(tmp_path: Path) -> None:
    source = tmp_path / "README.md"
    guide = tmp_path / "docs" / "guide.md"
    guide.parent.mkdir()
    guide.write_text(
        '## First step\n```python\n## A comment\n```\n## First step\n<a id="an_item"></a>\n', encoding="utf-8"
    )
    (tmp_path / "CONTRIBUTING.md").touch()
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "README.md").touch()
    source.write_text("[Step](docs/guide.md#first-step-1) [Item](docs/guide.md#an_item)", encoding="utf-8")
    assert _checked_links(tmp_path) == {(source, guide)}
    for target in ("missing.md", "docs/guide.md#a-comment"):
        source.write_text(f"[Broken]({target})", encoding="utf-8")
        with pytest.raises(AssertionError, match="README.md:1"):
            _checked_links(tmp_path)
