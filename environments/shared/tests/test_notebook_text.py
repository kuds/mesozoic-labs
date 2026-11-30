"""The SB3 notebook's text: plain words for users, the decision log for maintainers, and nothing lost on the way.

``notebooks/sb3_training.ipynb`` is read by people training a model, not by the people who decided how it works. Its
markdown, its code comments and the strings its cells print or raise therefore name no decision ID, cleanup or pull
request number, plan section sign or date: the notebook's intro links the decision log once, for maintainers, and
defines the few words the rest of the text needs. The same holds for the messages of the three library modules the
notebook's cells call (``notebook_session``, ``notebook_resume``, ``notebook_publish``) and of ``run_tree``, whose
run-ID refusals the storage cell raises; their docstrings and comments are maintainer text and may cite the log.

The detail that left the notebook with that cleanup went to the page or docstring that owns it, and the last class
here pins it there, so a later edit of those pages cannot drop it silently:

* the resume edge cases: the recipes page's "Resuming an interrupted stage" and its widen paragraph;
* the walk's command and judge: the recipes page's "One trunk, one leaf per behavior";
* the publish cell's full refusal list and a late replicate's hand-typed route: RESULT_BUNDLES.md's
  "Publishing a run the chain loop left unpublished";
* the ``RUN_ID`` rules: DRIVE_LAYOUT.md's "Run ids";
* the critic phase's notebook rules and the archive preflight's history: their modules' docstrings.

The recipes page's copy of the configuration cell's knob lines is pinned to the cell, line for line.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path
from typing import Any

import pytest

from environments.shared import (
    critic_phase,
    notebook_publish,
    notebook_resume,
    notebook_session,
    policy_loading,
    run_tree,
)
from environments.shared.stage_manifest import RECIPE_STATUSES

from .notebook_cells import REPO_ROOT, cell_index, load_notebook
from .test_drive_layout import _markdown_anchors
from .test_sb3_notebook_pins import CONFIG_CELL_MARKER, NOTEBOOK_PATH, RESUME_CELL_MARKER

#: What a maintainer's citation looks like: a decision ID (``D-A25``), a gait question, cleanup, PR or review-row
#: number, a numbered decision ("decision 6 (b)", "decision D5"), an appendix-style id ("(A10)"), a plan section sign,
#: an ISO date, or "the maintainer's decision".
CITATION = re.compile(
    r"\bD-[A-Z]\d+\b"
    r"|\bGQ-\d+|\bCU-\d+|\bPR-\d+|\bROW-\d+"
    r"|\bdecisions? D?\d"
    r"|\(A\d+\)"
    r"|§"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|maintainer's (?:decision|request)",
    re.IGNORECASE,
)
GITHUB = "https://github.com/kuds/mesozoic-labs/blob/main/"
DECISION_LOG = GITHUB + "docs/BEHAVIOR_RECIPES_PLAN.md#6-decisions-and-assumptions"
RECIPES = REPO_ROOT / "website" / "docs" / "training" / "recipes.md"
RESULT_BUNDLES = REPO_ROOT / "docs" / "RESULT_BUNDLES.md"
DRIVE_LAYOUT = REPO_ROOT / "docs" / "DRIVE_LAYOUT.md"


def _cells() -> "list[dict[str, Any]]":
    cells: list[dict[str, Any]] = load_notebook(NOTEBOOK_PATH)["cells"]
    return cells


def _source(cell: "dict[str, Any]") -> str:
    return "".join(cell["source"])


def _comments_and_strings(source: str) -> list[str]:
    """Every comment and string literal of a code cell: its comments, docstrings and messages."""
    found = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type in (tokenize.COMMENT, tokenize.STRING) or token.type == getattr(tokenize, "FSTRING_MIDDLE", -1):
            found.append(token.string)
    return found


def _messages(module) -> list[str]:
    """The string constants of *module* that are not docstrings: what it prints, raises or builds a message from."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def _plain(text: str) -> str:
    """*text* with every run of whitespace one space, so a phrase matches across the page's line wrapping."""
    return " ".join(text.split())


def _section(path: Path, heading: str) -> str:
    """The body of *path*'s *heading* section (any level), up to the next heading of that level or higher; a ``#``
    line inside a fenced code block is no heading."""
    level = None
    body: list[str] = []
    fenced = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        found = None if fenced else re.match(r"(#+) (.+?) *$", line)
        if level is None:
            if found and found.group(2) == heading:
                level = len(found.group(1))
            continue
        if found and len(found.group(1)) <= level:
            break
        body.append(line)
    assert level is not None, f"{path.name} has no '{heading}' section"
    return _plain("\n".join(body))


class TestNoDecisionCitations:
    def test_the_pattern_catches_each_kind_of_citation_and_nothing_plain(self):
        for cited in (
            "(decision D-D79)",
            "D-A25",
            "GQ-3",
            "cleanup CU-6",
            "PR-14a",
            "ROW-4/6",
            "decision 6 (b)",
            "decision D5",
            "(A10)",
            "BEHAVIOR_RECIPES_PLAN §4.7",
            "removed on 2026-11-28",
            "(the maintainer's decisions of 2026-11-26)",
        ):
            assert CITATION.search(cited), cited
        for plain in (
            "docs/BEHAVIOR_RECIPES_PLAN.md#6-decisions-and-assumptions",
            "mujoco==3.10.0",
            '"20260924_120000"',
            "stageN_*",
            "D-shaped",
            "the decision log",
            "%Y%m%d_%H%M%S",
        ):
            assert not CITATION.search(plain), plain

    def test_the_notebook_text_names_no_decision_date_or_plan_section(self):
        """Markdown, comments, docstrings and messages alike: the decision log is linked once, from the intro."""
        found = []
        for index, cell in enumerate(_cells()):
            source = _source(cell)
            texts = [source] if cell["cell_type"] == "markdown" else _comments_and_strings(source)
            found += [
                f"cell {index}: {match.group(0)!r} in {text[:80]!r}"
                for text in texts
                for match in CITATION.finditer(text)
            ]
        assert not found, "\n".join(found)

    @pytest.mark.parametrize(
        "module", [notebook_session, notebook_resume, notebook_publish, run_tree], ids=lambda m: m.__name__
    )
    def test_the_messages_of_the_notebook_modules_name_no_decision_or_date(self, module):
        messages = _messages(module)
        assert messages
        cited = [message for message in messages if CITATION.search(message)]
        assert not cited, cited


class TestTheIntro:
    def test_the_intro_defines_the_words_the_notebook_uses(self):
        intro = _source(_cells()[1])
        assert intro.startswith("# Mesozoic Labs")
        glossary = intro[intro.index("**Words used below.**") :]
        for term in (
            "*Stage*",
            "*node*",
            "*Check*",
            "*gate*",
            "*certified*",
            "*Handoff*",
            "*Trunk*",
            "*Bundle*",
            "`partial`",
            "`complete`",
            "*Recipe status*",
        ):
            assert term in glossary, term
        for status in RECIPE_STATUSES:
            assert f"`{status}`" in glossary, status

    def test_the_decision_log_is_linked_once_at_the_end_of_the_intro(self):
        cells = [_source(cell) for cell in _cells()]
        assert sum(cell.count("BEHAVIOR_RECIPES_PLAN") for cell in cells) == 2, "the link's text and its target"
        last = cells[1].rstrip().splitlines()[-1]
        assert last.startswith("For maintainers:") and f"({DECISION_LOG})" in last

    def test_the_configuration_guide_names_the_recipe_status(self):
        sources = [_source(cell) for cell in _cells()]
        guide = sources[cell_index(sources, "- `BEHAVIOR`: the deliverable")]
        behavior = guide[guide.index("- `BEHAVIOR`") : guide.index("- `TRUNK_FROM`")]
        assert "recipe status (`tuned`, `pilot` or `held`)" in behavior
        assert "warns, without refusing, before a `held` stage trains" in behavior

    def test_every_github_link_reaches_its_file_and_heading(self):
        links = sorted(
            set(re.findall(re.escape(GITHUB) + r"([^)\s#]+)(?:#([^)\s]+))?", "".join(map(_source, _cells()))))
        )
        assert len(links) >= 8
        for path, fragment in links:
            target = REPO_ROOT / path
            assert target.is_file(), path
            if fragment:
                assert fragment in _markdown_anchors(target), f"{path}#{fragment}"


class TestTheDocsHoldWhatLeftTheNotebook:
    def test_the_recipes_page_copies_the_knob_lines_as_the_cell_has_them(self):
        page = RECIPES.read_text(encoding="utf-8")
        block = page.split("exposes six knobs in its configuration cell", 1)[1].split("```python\n", 1)[1]
        block = block.split("```", 1)[0]
        sources = [_source(cell) for cell in _cells()]
        config = sources[cell_index(sources, CONFIG_CELL_MARKER)].splitlines()
        copied = block.splitlines()
        assert [line.split(" ", 1)[0] for line in copied if not line.startswith("#")] == [
            "BEHAVIOR",
            "TRUNK_FROM",
            "RETRAIN_FROM",
            "RUN_LABEL",
            "RUN_ID",
            "RUN_KIND",
        ]
        missing = [line for line in copied if line not in config]
        assert not missing, f"lines the configuration cell no longer has: {missing}"

    def test_the_recipes_page_holds_the_resume_edge_cases(self):
        """What section 5 of the notebook names only by its link: the trunk without ``trunk_run.json``, the finished
        and the cut-short node (D-D16 and its amendment), the judge-first rule (cleanup decision 6 (b)), the integrity
        checks, older commits and what the re-saved records keep."""
        resume = _section(RECIPES, "Resuming an interrupted stage")
        for phrase in (
            # The trunk record (cleanup decision 4 (a)), and the fallback for a run opened before it existed.
            "Set `TRUNK_FROM` to the value the run's `trunk_run.json` records",
            "`Trunk record:`",
            "decision 4 (a)",
            "the resume cell refuses a resume under any other trunk",
            "remove the file and pin `TRUNK_FROM` by the nearest ancestor record",
            "A run without `trunk_run.json`",
            "nearest the interrupted node",
            "not necessarily the trunk",
            "may select a newer run",
            "never follows this run's own ancestor records",
            # Which nodes resume, and the judge-first rule.
            "the N of its `stageN_*` checkpoint files (not the resolve table's `#` or the `NN_` directory prefix)",
            'set `RETRAIN_FROM = ""`',
            "decision 6 (b)",
            "is judged here too",
            "A reused ancestor's record stays the node",
            "a node the run holds as an `ancestors/` record is never resumed: the cell refuses it",
            # D-D16 (a) and its amendment.
            "is never retrained",
            "`gate_verdict.json` or an intact final checkpoint pair",
            "a `RESUME_STAGE` left set does not stop a later Run all",
            "a new attempt, in a fresh `RUN_ID`",
            "within one checkpoint cadence (100k steps) of the budget",
            "a spent budget without an intact final pair is refused too",
            # PPO only.
            'refuses an `ALGORITHM` other than `"ppo"`',
            "SAC restarts its step counter on a load",
            # The integrity checks and the recipe digest.
            "never resumed without its sidecar",
            "`hyperparameters_sha256`",
            "which the task fingerprint does not cover",
            "a `RUN_LABEL` other than the recorded label (an empty one keeps it)",
            # Older commits, the REPO_REF floor and the warnings.
            "`environments/shared/notebook_session.py`, which the storage cell imports",
            "resumes at `main` like any other",
            "Opening the notebook itself at such a commit resumes it without these protections",
            "`provenance.json` records another target deliverable",
            "interrupt the run before the chain loop starts",
            # What the re-saved records keep.
            "load lineage",
            "`run.resume_sessions`",
            "`diagnostics.prior_<UTC>.npz`",
            "`run.duration_seconds` is the earlier sessions' time plus this one's",
            # Re-entering a run, and an older policy interface.
            "for three things only",
            "**new** `RUN_ID`, never by pointing `RUN_ID` at the old run",
            "`python -m environments.shared.scripts.widen_checkpoint --help`",
        ):
            assert phrase in resume, phrase

    def test_the_recipes_page_holds_the_widen_route(self):
        """A checkpoint of an older policy interface is widened on the command line into a new run, judged in the
        notebook under the parent's seed with no trunk (D-C13, D-C14, D-D14; D-C17's bound as the tool's flag)."""
        notebook = _section(RECIPES, "In the notebook")
        for phrase in (
            "environments.shared.scripts.widen_checkpoint ... --to-stage-dir",
            "--max-revision-gap N",
            "D-C17",
            "`--label`",
            "`SEED` set to the parent's seed",
            'TRUNK_FROM = ""',
            "D-C14",
            "the chain loop judges the widened root before it consults any trunk",
            "D-C13",
            "D-D14",
        ):
            assert phrase in notebook, phrase

    def test_the_recipes_page_gives_the_walks_numbers(self):
        """The walk's command and judge, which section 2 of the notebook links (decision D-D62)."""
        walk = _section(RECIPES, "One trunk, one leaf per behavior")
        for phrase in (
            "between half and all of the model's cruise speed",
            "up to 15 degrees off the spawn heading",
            "in about 15% of episodes, an exactly zero command",
            "from a quarter of the end speeds over the first 2M steps",
            "It is judged after training by the `walk` profile",
            "Its handoff is the pair the gate prefers",
        ):
            assert phrase in walk, phrase

    def test_result_bundles_holds_the_publish_cells_rules(self):
        publish = _section(RESULT_BUNDLES, "Publishing a run the chain loop left unpublished")
        for phrase in (
            "`PUBLISH_RUN = True`",
            "It reads the run's records, not the chain loop's state",
            "a stance node's probes run last and are report only",
            "a seed replicate that certified after its bundle was written",
            "`SPECIES`, `EMBODIMENT`, `BEHAVIOR`, `ALGORITHM`, `SEED`, `N_ENVS`, `RUN_KIND`, `QUICK_TEST` and `TRUNK_FROM`",
            "a run that never wrote a bundle records no target",
            "select section 5's first cell and choose Runtime > Run before",
            "Skip the resume cell and the chain loop",
            "Run all works too when every node of the chain passed",
            "`from google.colab import drive; drive.flush_and_unmount()`",
            # A complete run: reported and skipped, and a late replicate's hand-typed route.
            "the cell says so, writes nothing and lets Run all go on",
            "a hand-typed `save_run_bundle(chain_results(), model_id=MODEL_ID)`",
            "in a session run up to the chain loop rather than Run all",
            # The refusals.
            "records (it would retarget the run",
            "a run that holds no node of the model",
            "nor, for an ancestor, recorded as reused from another run (`ancestors/<id>/ancestor.json`)",
            "a verdict that records no `stage_result`",
            "a node judged in the run that the bundle would leave out",
            "whose hash-bound pair is not in this run",
            "(`select_handoff_checkpoint`",
            "`models/handoff_choice.json`",
            "Leave `PUBLISH_RUN = False` in a session that trains",
        ):
            assert phrase in publish, phrase

    def test_drive_layout_holds_the_run_id_rules(self):
        run_ids = _section(DRIVE_LAYOUT, "Run ids")
        for phrase in (
            '`RUN_ID = ""` keeps the run the storage cell resolved last in this runtime',
            "after setting another id, run the storage cell again",
            "A new id uses only ASCII letters, digits, `_` and `-`, and starts with a letter or a digit",
            "A run the tree already holds is re-entered whatever its characters",
            "an id that names no run in the selected tree but a run in another of the model's trees",
            "an id that a run of another model has, in any of that model's trees for either algorithm, is refused, "
            "naming every run of the id",
            "and so is re-entering a run of this model",
            "An explicit id prints a banner naming the model, the algorithm, the run tree and its kind, whether the "
            "run is new or re-entered, and every other run of that id under `LOG_BASE`",
        ):
            assert phrase in run_ids, phrase
        screens = _section(DRIVE_LAYOUT, "Other trees")
        for phrase in (
            "a fresh runtime resets `RUN_KIND`, so set it again to re-enter or resume a screen",
            "A screen pins a screen trunk as `../<algo>_screen/<id>`",
            "a certification run refuses a trunk under `<algo>_screen/` or `<algo>_quick_test/`",
            "never train one from a screen's weights",
        ):
            assert phrase in screens, phrase

    def test_the_docstrings_hold_the_critic_phase_and_preflight_detail(self):
        phase = _plain(critic_phase.__doc__ or "")
        for phrase in (
            "ramp min(k, S) / S",
            "a resume must set it again",
            "A same-stage resume refuses a checkpoint whose critic reads another phase, or none",
            "the parent's three phase inputs are dropped from the critic",
            "is given the node's, starting at zero",
            "A certified node the chain loop reuses keeps the setting it was trained with",
        ):
            assert phrase in phase, phrase
        preflight = _plain(policy_loading.sb3_archive_load_preflight.__doc__ or "")
        for phrase in (
            "Colab's image moved from Python 3.12.13",
            "inside the widen tool's self-verification",
            "flushed immediately before the one load",
            "a failure halts the notebook's Run all before any training",
        ):
            assert phrase in preflight, phrase

    def test_the_resume_prose_links_the_page_that_holds_its_detail(self):
        sources = [_source(cell) for cell in _cells()]
        prose = sources[cell_index(sources, RESUME_CELL_MARKER) - 1]
        assert GITHUB + "website/docs/training/recipes.md#resuming-an-interrupted-stage" in prose
