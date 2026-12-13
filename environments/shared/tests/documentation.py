"""Repository Markdown covered by the living documentation checks."""

from pathlib import Path

from environments.shared.paths import REPOSITORY_ROOT

DATED_DIRECTORIES = ("investigations", "reviews")


def living_docs(root: Path = REPOSITORY_ROOT) -> list[Path]:
    """Maintained Markdown sources for the landing record and local link checks."""
    docs = [
        path
        for path in (root / "docs").rglob("*.md")
        if path.relative_to(root / "docs").parts[0] not in DATED_DIRECTORIES
    ]
    return sorted(
        {
            root / "README.md",
            root / "CONTRIBUTING.md",
            root / "results" / "README.md",
            *docs,
            *root.glob("environments/*/README.md"),
        }
    )
