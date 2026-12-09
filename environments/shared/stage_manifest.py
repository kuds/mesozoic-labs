"""Semantic stage identity: the per-model stage manifest, v2 (a DAG on ids).

Why (STAGE1_SPLIT_PLAN §4, decided 2026-08-15): the T-Rex curriculum gains a
real fourth stage — recovery — between stance and locomotion.  Renumbering
(recovery becomes 2, locomotion 3, bite 4) would silently change what
"stage 2" and "stage 3" mean in every existing artifact, CSV, postmortem,
and website page.  The manifest replaces renumbering with stable semantic
IDs: a stage *is* its id, its display number is its position in the
manifest's order, and its historical integer identity — when it has one —
is carried explicitly as a ``legacy_number``.

The no-silent-renumbering guarantee, concretely: **an integer stage
reference always means the legacy number**, never the manifest position.
On the T-Rex, ``resolve(2)`` is locomotion today and stays locomotion after
the manifest gives locomotion position 3; the recovery stage, having no
legacy number, is reachable only by its semantic ID.  New code should iterate
``manifest.stages`` in order (positions 1..N) instead of ``range(1, 4)``;
old code and old artifacts keep meaning without translation.

Manifest v2 (BEHAVIOR_RECIPES_PLAN §4.1, adopted 2026-09-05) makes the
manifest a DAG on those ids.  Ids are an open vocabulary matching
:data:`STAGE_ID_PATTERN`; the four historical ids stay reserved
(:data:`RESERVED_STAGE_IDS`) and the legacy no-rewrite / no-reorder rules
are unchanged.  Each entry may declare three more keys:

* ``warm_start_from`` — the id of an EARLIER entry this node initialises
  from under ``initialize_next_stage``; absent means a root trained from
  scratch.  "Earlier" is enforced at load, so list order is a topological
  order by construction and every in-order walker stays correct.
* ``deliverable`` — this node's certified checkpoint is a published policy.
* ``recipe`` — the behavior label the node belongs to (``stance`` /
  ``recover`` / ``walk`` / ...).  A label resolves to its deepest
  deliverable in manifest order.  On every committed manifest ``stance`` is
  the stance node alone, ``recover`` the recovery node (stance -> recovery)
  where a model has one (decision D-D35; before it the recovery node was
  labelled ``stand`` too, so ``stand`` resolved to recovery on the T-Rex and
  both Compsognathus models), and ``walk`` the locomotion node, where every
  chain ends since the ``hunt`` nodes were removed (decision D-D59).  A
  label may equal a stage id only when it resolves to that stage, as
  ``stance`` does (decision D-D38).  The stance node's label was ``stand``
  until D-D38; a retired label (:data:`RETIRED_RECIPE_LABELS`: ``stand``,
  renamed, and ``hunt``, removed) does not resolve and is refused naming
  what to use instead, the rule for retired identifiers of decision D-D33.
  A retired stage id (:data:`RETIRED_STAGE_IDS`) is refused the same way
  wherever a stage id is taken, and a run folder named with one is
  explained, never read (decision D-D82 (5)).

**Recipes are derived from the edges, never declared in a second table**: a
recipe is a deliverable plus its ``warm_start_from`` chain
(:meth:`StageManifest.chain_for`).

Two vocabularies live on one manifest (plan §7):

* **advancing** stages (:attr:`StageManifest.advancing_stages`) are the
  legacy-numbered ones — the integer-keyed vocabulary of
  ``CurriculumManager`` and ``thresholds_from_configs``, and the schema-v3
  historical-bundle completeness rule;
* **deliverables** (:attr:`StageManifest.deliverables`) are the publication
  vocabulary.

They coincide for the legacy trio only by coincidence.

A v1 manifest reads bit-identically to before: the same entries and
advancing trio, with ``warm_start_from`` derived as the previous advancing
entry and ``deliverable`` set on the last advancing entry only
(:func:`_derive_legacy_edges`).  Stance and walk become deliverables only
where a v2 file declares them.

Every model (species, embodiment; decision D-D33) declares its manifest in
``configs/<species>/<embodiment>/stages.toml``, and a model without one is
refused.  The manifest once synthesized from ``stage{1,2,3}_*.toml`` file
names for a species without a ``stages.toml`` is gone: stage files are named
by their stage, with no number (decision D).
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from .model_id import ModelId

STAGE_MANIFEST_SCHEMA_V1 = "mesozoic.stage-manifest/v1"
STAGE_MANIFEST_SCHEMA_V2 = "mesozoic.stage-manifest/v2"
#: Every schema this reader accepts.
STAGE_MANIFEST_SCHEMAS = (STAGE_MANIFEST_SCHEMA_V1, STAGE_MANIFEST_SCHEMA_V2)

#: The four historical ids (STAGE1_SPLIT_PLAN §4).  Since manifest v2 this is
#: NO LONGER the complete vocabulary — any id matching
#: :data:`STAGE_ID_PATTERN` may be declared — but these four keep their
#: meaning everywhere: model-free readers (:func:`stage_ref_from_dirname`,
#: ``evaluation.detect_stage_from_path``) recognise them
#: without a manifest in hand, and the numbered three map through
#: :data:`LEGACY_STAGE_IDS`.  ``behavior`` (legacy stage 3, the hunt) stays
#: reserved although no committed manifest declares it since decision D-D59:
#: old run directories still carry it.  The loader still accepts a
#: ``behavior`` node with legacy number 3 under any label but ``hunt``, as the
#: test ladder (``tests/ladder_helpers.py``) declares one.
RESERVED_STAGE_IDS = ("stance", "recovery", "locomotion", "behavior")

#: Semantic identity of the historical numeric stages, used to validate that
#: a declared manifest's legacy claims agree with history.
LEGACY_STAGE_IDS = {1: "stance", 2: "locomotion", 3: "behavior"}

#: The open id vocabulary.  Lower-case, digits and underscores, so an id is
#: a valid file prefix, directory suffix and TOML bare key.
STAGE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
#: Ids of this shape are refused: they would collide with ``stage_label``'s
#: integer form, ``find_stage_dir``'s exact ``stage{N}`` probe and
#: ``detect_stage_from_path``'s legacy token.
_LEGACY_LABEL_SHAPE = re.compile(r"^stage[0-9]+$")
#: The ``{position:02d}_{id}`` directory form (:func:`stage_dirname`).
_POSITION_PREFIXED_DIRNAME = re.compile(r"^[0-9]{2}_(?P<id>[a-z][a-z0-9_]*)$")

_V1_ENTRY_KEYS = frozenset({"id", "config", "legacy_number"})
_V2_ENTRY_KEYS = _V1_ENTRY_KEYS | {"warm_start_from", "deliverable", "recipe"}

#: How a recipe label was retired: renamed (its nodes live on under the
#: replacement label) or removed (its nodes are gone; the replacement is the
#: behavior they were trained from, the nearest one still published).
RETIRED_RENAMED = "renamed"
RETIRED_REMOVED = "removed"

#: Recipe labels retired by a decision: the old label, mapped to the label to
#: use instead, the decision, and how it was retired (:data:`RETIRED_RENAMED`
#: or :data:`RETIRED_REMOVED`).  A retired label is no alias: it does not
#: resolve (decision D-D33's rule for retired identifiers), and every place
#: that takes a label refuses it naming what to use instead
#: (:func:`retired_recipe_label_message`): :meth:`StageManifest.resolve_behavior`
#: (the notebook's ``BEHAVIOR``, ``curriculum --target``, ``train_curriculum``'s
#: ``target`` and the species manifest's deliverables) and the loader (a
#: manifest declaring one).  ``stand`` was renamed to ``stance`` (decision
#: D-D38); ``hunt`` was removed with every hunt node, each of which
#: warm-started from the walk (decision D-D59).  A replacement that is itself
#: retired is followed, so the pointer names the label in use and gives its
#: history in one hop (decision D-D82 (5)).
RETIRED_RECIPE_LABELS: "dict[str, tuple[str, str, str]]" = {
    "stand": ("stance", "D-D38", RETIRED_RENAMED),
    "hunt": ("walk", "D-D59", RETIRED_REMOVED),
}

#: Stage ids retired by a decision: the old id, mapped to the id that replaced
#: it and the decision.  Renames only: a node removed with its id keeps that id
#: reserved instead (``behavior``, decision D-D59), because the runs that
#: trained it still name it.  A retired id is no alias.  It does not resolve,
#: under decision D-D33's rule for retired identifiers, so results saved under
#: it stop resolving (decision D-D82 (6)).  Every place that takes a stage id
#: refuses it, naming the replacement (:func:`retired_stage_id_message`):
#: :meth:`StageManifest.by_id` (:func:`refuse_retired_stage_id`), and through
#: it every stage reference (``resolve``, ``chain_for``, ``stage_dirname``,
#: ``resolve_stage_key``, ``config.load_stage_config`` and a stage TOML's
#: ``extends``); ``train_base.train`` and ``config._resolved_stage_id``,
#: before they index or fall back; :meth:`StageManifest.resolve_behavior`;
#: the loader, for a manifest that declares one as an id, a
#: ``warm_start_from`` or a recipe label; the CLI's ``--override``,
#: ``train --stage`` and ``eval --stage`` and ``evaluation.evaluate``
#: (:func:`unknown_stage_message`); a behavior recipe's ``parent``; and a
#: checkpoint's recorded task fingerprint
#: (``task_fingerprint.validate_declared_parent``).  A run folder or an
#: ``ancestors/<id>/`` record named with a retired id is explained, never read
#: (:func:`retired_stage_dir_message`, decision D-D82 (5)).  When a
#: replacement is itself retired, the pointer follows it, naming the id in use
#: together with its history.  No id is retired yet: decision D-D82 retires
#: ``stance``, ``locomotion`` and ``recovery`` (renamed ``hold``, ``locomote``
#: and ``recover``) in the change that renames them.
RETIRED_STAGE_IDS: "dict[str, tuple[str, str]]" = {}

#: One retirement of a chain: (retired name, replacement, decision, how).
_Hop = tuple[str, str, str, str]


def _retirement_hops(table: "Mapping[str, tuple[str, ...]]", name: str) -> "list[_Hop]":
    """*name*'s retirements in order, each ``(retired, replacement, decision, how)``.

    The replacement is followed while it is retired too, so the last hop's
    replacement is the name in use.  A :data:`RETIRED_STAGE_IDS` entry, which
    carries no ``how``, is a rename.  A cycle raises :class:`RuntimeError`
    (:func:`_check_retired_names` refuses one at import).
    """
    hops: list[_Hop] = []
    current = name
    while current in table:
        if any(hop[0] == current for hop in hops):
            raise RuntimeError(f"retired names form a cycle through {current!r}: {[hop[0] for hop in hops]}")
        entry = table[current]
        hops.append((current, entry[0], entry[1], entry[2] if len(entry) > 2 else RETIRED_RENAMED))
        current = entry[0]
    return hops


def _retirement_history(hops: "list[_Hop]") -> str:
    """The history clause of a chain: a rename after a rename elides its verb, and the name a removal
    points to is the behavior the removed nodes were trained from."""
    clauses: list[str] = []
    previous: "str | None" = None
    for old, replacement, decision, how in hops:
        subject = f"{old!r}, the behavior those nodes were trained from," if previous == RETIRED_REMOVED else repr(old)
        if how == RETIRED_REMOVED:
            clauses.append(f"{subject} was removed with every node it labelled (decision {decision})")
        elif previous == RETIRED_RENAMED:
            clauses.append(f"{subject} to {replacement!r} (decision {decision})")
        else:
            clauses.append(f"{subject} was renamed to {replacement!r} (decision {decision})")
        previous = how
    return " and ".join(clauses)


def _retirement_pointer(hops: "list[_Hop]") -> str:
    """The history, then the name in use: one hop, whatever the length of the chain (decision D-D82 (5))."""
    tail = ", the behavior those nodes were trained from" if hops[-1][3] == RETIRED_REMOVED else ""
    return f"{_retirement_history(hops)}; use {hops[-1][1]!r}{tail}"


def retired_recipe_label_message(name: str) -> str:
    """The pointer a retired recipe label is refused with.

    ``retired_recipe_label_message("stand")`` is ``"'stand' was renamed to
    'stance' (decision D-D38); use 'stance'"`` and
    ``retired_recipe_label_message("hunt")`` is ``"'hunt' was removed with
    every node it labelled (decision D-D59); use 'walk', the behavior those
    nodes were trained from"``.  A replacement that is retired too is
    followed: were ``stance`` renamed to ``hold`` by decision D-D82, ``stand``
    would read ``"'stand' was renamed to 'stance' (decision D-D38) and
    'stance' to 'hold' (decision D-D82); use 'hold'"``.  *name* must be a key
    of :data:`RETIRED_RECIPE_LABELS`.
    """
    return _retirement_pointer(_retirement_hops(RETIRED_RECIPE_LABELS, name))


def retired_stage_id_message(name: str) -> str:
    """The pointer a retired stage id is refused with, in the shape of the retired-label one.

    For an id renamed to ``'hold'`` by decision D-D82 it reads ``"'stance'
    was renamed to 'hold' (decision D-D82); use 'hold'"``; a chain of renames
    names the id in use, with its history.  *name* must be a key of
    :data:`RETIRED_STAGE_IDS`.
    """
    return _retirement_pointer(_retirement_hops(RETIRED_STAGE_IDS, name))


def refuse_retired_stage_id(owner: object, stage: object) -> None:
    """Raise :class:`StageManifestError` when *stage* is a retired stage id; return otherwise.

    The text is :meth:`StageManifest.by_id`'s, ``"<owner> has no stage
    'stance': 'stance' was renamed to 'hold' (decision D-D82); use 'hold'"``,
    so an entry point that takes a stage id before it reaches a manifest
    (``train_base.train`` before it indexes its stage configs,
    ``config._resolved_stage_id`` before it falls back) gives the same one.
    """
    if isinstance(stage, str) and stage in RETIRED_STAGE_IDS:
        raise StageManifestError(f"{owner} has no stage {stage!r}: {retired_stage_id_message(stage)}")


def unknown_stage_message(stage_ref: object, available: "Iterable[object]") -> str:
    """Why *stage_ref* names no stage of this model, for an entry point holding only its stage configs.

    The retired-id pointer for a retired stage id (:data:`RETIRED_STAGE_IDS`),
    else the list of the stages *available*.  Model-free: the command line's
    ``train --stage`` and ``eval --stage`` and ``evaluation.evaluate`` use it,
    so the three give one text.
    """
    if isinstance(stage_ref, str) and stage_ref in RETIRED_STAGE_IDS:
        return f"unknown stage {stage_ref!r} for this model: {retired_stage_id_message(stage_ref)}"
    return f"unknown stage {stage_ref!r} for this model; available: {sorted(map(str, available))}"


def _check_retired_names() -> None:
    """Refuse retirement tables that could misstate a name: called once at import, and by the tests.

    Each table is checked on its own, then the two together: every name is
    a valid stage id or label; no chain is a cycle, so each ends in a name
    in use; no retired id is still reserved or a legacy number's id (a rename
    replaces it there in the same change, decision D-D82 (2)); a rename is
    one to one, so a legacy number's earlier names are found by walking
    back; a name retired both as a stage id and as a recipe label has one
    pointer; and no chain ends in a name the other table retires, so every
    pointer is one hop.  Deliberately a raise, not an assert, as
    ``curriculum.gate_schema``'s import checks are: ``python -O`` strips
    asserts.
    """
    tables: "dict[str, Mapping[str, tuple[str, ...]]]" = {
        "RETIRED_RECIPE_LABELS": RETIRED_RECIPE_LABELS,
        "RETIRED_STAGE_IDS": RETIRED_STAGE_IDS,
    }
    for table_name, table in tables.items():
        for value in [name for key, entry in table.items() for name in (key, entry[0])]:
            if STAGE_ID_PATTERN.match(value) is None or _LEGACY_LABEL_SHAPE.match(value):
                raise RuntimeError(f"{table_name}: {value!r} is not a valid stage id or recipe label")
        for key in table:
            _retirement_hops(table, key)
    still_live = sorted(set(RETIRED_STAGE_IDS) & (set(RESERVED_STAGE_IDS) | set(LEGACY_STAGE_IDS.values())))
    if still_live:
        raise RuntimeError(
            f"RETIRED_STAGE_IDS retires {still_live}, which RESERVED_STAGE_IDS or LEGACY_STAGE_IDS still name; "
            "a rename replaces them there in the same change"
        )
    by_replacement: dict[str, list[str]] = {}
    for old, entry in RETIRED_STAGE_IDS.items():
        by_replacement.setdefault(entry[0], []).append(old)
    for olds in by_replacement.values():
        if len(olds) > 1:
            raise RuntimeError(f"RETIRED_STAGE_IDS renames {sorted(olds)} to one id; a rename is one to one")
    for name in sorted(set(RETIRED_STAGE_IDS) & set(RETIRED_RECIPE_LABELS)):
        if retired_stage_id_message(name) != retired_recipe_label_message(name):
            raise RuntimeError(
                f"{name!r} is retired as a stage id and as a recipe label with different pointers; "
                "a name means one thing"
            )
    for table_name, other_name in (
        ("RETIRED_RECIPE_LABELS", "RETIRED_STAGE_IDS"),
        ("RETIRED_STAGE_IDS", "RETIRED_RECIPE_LABELS"),
    ):
        for key in tables[table_name]:
            end = _retirement_hops(tables[table_name], key)[-1][1]
            if end in tables[other_name]:
                raise RuntimeError(
                    f"{table_name}: {key!r} points to {end!r}, which {other_name} retires; enter {end!r} in "
                    f"{table_name} too, so the pointer names the name in use"
                )


_check_retired_names()


_CONFIGS_DIR = Path(__file__).resolve().parent.parent.parent / "configs"


class StageManifestError(RuntimeError):
    """A stage manifest is missing, malformed, or self-contradictory."""


@dataclass(frozen=True)
class StageEntry:
    """One stage (node) of a model's curriculum."""

    id: str
    #: 1-based order in the curriculum — the DISPLAY number.  For a model
    #: with a recovery stage this diverges from legacy_number (locomotion is
    #: position 3, legacy 2); artifacts written by manifest-aware code carry
    #: the id, and integers in old artifacts resolve through legacy_number.
    position: int
    #: TOML file name under configs/<species>/<embodiment>/.
    config_file: str
    #: The integer this stage was known as before the manifest, or None for
    #: stages (recovery) that never had a numeric identity.
    legacy_number: int | None
    #: The id of the EARLIER entry this node initialises from
    #: (``initialize_next_stage``, lineage recorded), or None for a root.
    warm_start_from: str | None = None
    #: Whether this node's certified checkpoint is a published policy.
    deliverable: bool = False
    #: The behavior label this node belongs to, or None.
    recipe: str | None = None

    @property
    def reference(self) -> "int | str":
        """The canonical in-memory reference for this stage.

        The one spelling writers use (load_all_stages keys, stage-result
        dicts, CSV cells): the legacy number where one exists — so every
        pre-manifest artifact and consumer keeps its meaning — and the
        semantic id otherwise (recovery, and every open id).
        """
        return self.legacy_number if self.legacy_number is not None else self.id

    @property
    def key(self) -> str:
        """The canonical serialized key: :attr:`reference` forced to a string.

        JSON object keys and CSV cells cannot hold integers, so ``2``
        serializes as ``"2"`` and ``"recovery"`` as itself.  Readers accept
        the wider vocabulary via :func:`resolve_stage_key`; writers emit
        only this spelling so two artifacts cannot name one stage two ways.
        """
        return str(self.reference)

    @property
    def has_parent(self) -> bool:
        """Whether this node has an edge — the thing entry shaping keys on."""
        return self.warm_start_from is not None


@dataclass(frozen=True)
class StageManifest:
    #: The model whose ``configs/<species>/<embodiment>/stages.toml`` this
    #: is; None for a file read by :func:`load_stage_manifest_file`, which
    #: takes no identity.
    model_id: ModelId | None
    stages: tuple[StageEntry, ...]
    #: The schema string the file declared.
    schema: str

    @property
    def _owner(self) -> str:
        """How messages name the manifest: its model, else "this stage manifest"."""
        return str(self.model_id) if self.model_id is not None else "this stage manifest"

    def by_id(self, stage_id: str) -> StageEntry:
        for entry in self.stages:
            if entry.id == stage_id:
                return entry
        # A retired id is refused naming its replacement (decision D-D82 (5)),
        # never listed as a typo.
        refuse_retired_stage_id(self._owner, stage_id)
        known = [entry.id for entry in self.stages]
        raise StageManifestError(f"{self._owner} has no stage {stage_id!r}; declared stages: {known}")

    def by_legacy_number(self, number: int) -> StageEntry:
        for entry in self.stages:
            if entry.legacy_number == number:
                return entry
        raise StageManifestError(
            f"{self._owner} has no stage with legacy number {number}; integer references resolve "
            "through legacy numbers only (a stage without one, like recovery, must be named by ID)"
        )

    def resolve(self, ref: "int | str") -> StageEntry:
        """Resolve a stage reference: str = semantic ID, int = LEGACY number.

        Integers deliberately do not mean positions — that is the entire
        no-silent-renumbering guarantee (module docstring).
        """
        if isinstance(ref, bool):
            raise StageManifestError(f"invalid stage reference {ref!r}")
        if isinstance(ref, str):
            return self.by_id(ref)
        if isinstance(ref, int):
            return self.by_legacy_number(ref)
        raise StageManifestError(f"invalid stage reference type {type(ref).__name__}")

    @property
    def advancing_stages(self) -> "tuple[StageEntry, ...]":
        """The stages whose gates advance the curriculum, in manifest order.

        Defined as the stages carrying a legacy number: the integer-keyed
        vocabulary of ``CurriculumManager`` and ``thresholds_from_configs``,
        and the schema-v3 historical-bundle completeness rule
        ("a complete curriculum recorded a handoff per advancing stage",
        bundle/catalog migration 2026-08-23).  This is NOT the publication
        vocabulary — that is :attr:`deliverables` (manifest v2) — and the two
        coincide for the legacy trio only by coincidence (plan §4.2
        "Curriculum manager", §7 risk 1).  Recovery and every open id are
        non-advancing by construction: they are judged post-stage, and a
        future stage that is numbered-but-non-advancing or
        semantic-but-advancing must revisit this property, not work around
        it.
        """
        return tuple(entry for entry in self.stages if entry.legacy_number is not None)

    @property
    def deliverables(self) -> "tuple[StageEntry, ...]":
        """The nodes whose certified checkpoints are published, in manifest order."""
        return tuple(entry for entry in self.stages if entry.deliverable)

    @property
    def recipe_labels(self) -> "tuple[str, ...]":
        """Every recipe label the manifest carries, in first-appearance order."""
        return tuple(dict.fromkeys(entry.recipe for entry in self.stages if entry.recipe is not None))

    def parent_of(self, ref: "int | str") -> "StageEntry | None":
        """The node *ref* warm-starts from, or None for a root."""
        entry = self.resolve(ref)
        if entry.warm_start_from is None:
            return None
        return self.by_id(entry.warm_start_from)

    def ancestors(self, ref: "int | str") -> "tuple[StageEntry, ...]":
        """*ref*'s ancestor chain, root first, EXCLUDING *ref* itself.

        Terminates because the loader only accepts edges to earlier entries.
        """
        chain: list[StageEntry] = []
        node = self.parent_of(ref)
        while node is not None:
            chain.append(node)
            node = self.parent_of(node.id)
        return tuple(reversed(chain))

    def chain_for(self, ref: "int | str") -> "tuple[StageEntry, ...]":
        """The recipe that ends at *ref*: its ancestors root-first, then *ref*."""
        return self.ancestors(ref) + (self.resolve(ref),)

    def resolve_behavior(self, name: str) -> StageEntry:
        """Resolve a behavior name to the deliverable node it means.

        A recipe label resolves to the LAST deliverable carrying it in
        manifest order (list order is topological, so last is deepest along
        its chain).  Otherwise *name* must be the id of a deliverable node.
        The label-before-id precedence is unambiguous because the loader
        accepts a label equal to a stage id only when it resolves to that
        stage (``stance``, decision D-D38), so a label and an id never name
        two nodes.  A retired label (:data:`RETIRED_RECIPE_LABELS`) is
        refused naming what to use instead, whatever the manifest declares,
        so a custom manifest's stage whose id is a retired label (no
        committed manifest has one) is never a behavior; stage-id references
        (:meth:`by_id`, :meth:`resolve`) still name it.  A retired stage id
        (:data:`RETIRED_STAGE_IDS`) is refused the same way, whatever the
        manifest declares (decision D-D82 (5)).
        """
        if name in RETIRED_RECIPE_LABELS:
            raise StageManifestError(f"{self._owner} has no behavior {name!r}: {retired_recipe_label_message(name)}")
        if name in RETIRED_STAGE_IDS:
            raise StageManifestError(f"{self._owner} has no behavior {name!r}: {retired_stage_id_message(name)}")
        labelled = [entry for entry in self.deliverables if entry.recipe == name]
        if labelled:
            return labelled[-1]
        try:
            entry = self.by_id(name)
        except StageManifestError:
            raise StageManifestError(
                f"{self._owner} has no behavior {name!r}; recipe labels: {list(self.recipe_labels)}, "
                f"deliverable ids: {[entry.id for entry in self.deliverables]}"
            ) from None
        if not entry.deliverable:
            raise StageManifestError(
                f"{self._owner} stage {name!r} is not a deliverable, so it is not a behavior a chain can "
                "target; train it on its own through the notebook's manual single-node cell"
            )
        return entry


def _derive_legacy_edges(entries: "list[StageEntry]") -> "list[StageEntry]":
    """The v1 reading of the DAG: bit-identical to pre-v2 behaviour.

    ``warm_start_from`` = the last advancing (legacy-numbered) entry at a
    lower position, or None — the 2026-08-23 lineage rule — so
    ``entry.has_parent == (entry.position > 1)`` on every legacy manifest,
    which is the entry-shaping bit-identity proof (plan §8.1, §8.3).
    ``deliverable`` = the last advancing entry only; no recipe labels.
    """
    advancing = [entry for entry in entries if entry.legacy_number is not None]
    last_advancing_id = advancing[-1].id if advancing else None
    derived: list[StageEntry] = []
    for entry in entries:
        previous = [candidate for candidate in advancing if candidate.position < entry.position]
        derived.append(
            replace(
                entry,
                warm_start_from=previous[-1].id if previous else None,
                deliverable=entry.id == last_advancing_id,
                recipe=None,
            )
        )
    return derived


def _legacy_meaning(stage_id: "str | None") -> str:
    """What a legacy number means, for the loader's "a legacy claim must not rewrite history" refusal.

    ``historically means 'locomotion'`` for an id never renamed, the text the
    refusal has always had, and ``means 'hold' (named 'stance' before decision
    D-D82)`` for one renamed since, its earlier names oldest first: a legacy
    number stays with its stage through a rename (decision D-D82 (2)), so the
    message names the id in use and the names it had.  The earlier names are
    found by walking :data:`RETIRED_STAGE_IDS` back, which is one to one
    (:func:`_check_retired_names`).
    """
    earlier: list[tuple[str, str]] = []
    current = stage_id
    while True:
        previous = [
            (old, entry[1])
            for old, entry in RETIRED_STAGE_IDS.items()
            if entry[0] == current and all(old != seen for seen, _ in earlier)
        ]
        if not previous:
            break
        earlier.insert(0, previous[0])
        current = previous[0][0]
    if not earlier:
        return f"historically means {stage_id!r}"
    named = " and ".join(f"{old!r} before decision {decision}" for old, decision in earlier)
    return f"means {stage_id!r} (named {named})"


def load_stage_manifest(model_id: ModelId, configs_dir: "Path | str | None" = None) -> StageManifest:
    """Load the model's declared manifest, ``configs/<species>/<embodiment>/stages.toml``.

    A model without one is refused: there is no manifest synthesized from
    stage file names (module docstring).  *configs_dir* replaces the
    repository's ``configs/`` root.  Everything the file can get wrong is
    refused by :func:`load_stage_manifest_file`.
    """
    base = Path(configs_dir) if configs_dir is not None else _CONFIGS_DIR
    model_dir = model_id.path(base)
    if not model_dir.is_dir():
        raise StageManifestError(f"config directory not found: {model_dir}")
    manifest_path = model_dir / "stages.toml"
    if not manifest_path.is_file():
        raise StageManifestError(f"{model_id} declares no stage manifest: {manifest_path} not found")
    return replace(load_stage_manifest_file(manifest_path), model_id=model_id)


def load_stage_manifest_file(path: "Path | str") -> StageManifest:
    """Read the stage manifest file at *path*, with no model identity.

    The reader under :func:`load_stage_manifest`, and the one a stage TOML's
    ``extends`` resolves through (``config._read_stage_toml``): the
    ``stages.toml`` beside that TOML, so no identity is read off directory
    names (review L2).  Config files resolve against *path*'s own directory.

    Fail-closed on everything a declared manifest can get wrong: a missing
    file, schema, malformed or duplicate IDs, missing config files,
    duplicate or historically-wrong legacy numbers, legacy ordering that
    disagrees with the declared order, and — under v2 — an edge that does
    not name an earlier entry, a non-boolean ``deliverable``, a recipe label
    that is malformed, retired (:data:`RETIRED_RECIPE_LABELS`, refused naming
    what to use instead) or equal to a stage id it does not resolve to, a
    numbered reserved id without its legacy number, or a manifest with
    nothing to publish.  A retired stage id (:data:`RETIRED_STAGE_IDS`) is
    refused naming its replacement wherever the file names one: as an id, a
    ``warm_start_from`` or a recipe label.  A v1 body carrying v2 keys is
    fatal rather than silently derived over.
    """
    manifest_path = Path(path)
    model_dir = manifest_path.parent
    if not manifest_path.is_file():
        raise StageManifestError(f"stage manifest not found: {manifest_path}")
    with open(manifest_path, "rb") as handle:
        raw = tomllib.load(handle)
    schema = raw.get("schema")
    if schema not in STAGE_MANIFEST_SCHEMAS:
        raise StageManifestError(
            f"{manifest_path} declares schema {schema!r}; this reader accepts one of {STAGE_MANIFEST_SCHEMAS}"
        )
    is_v2 = schema == STAGE_MANIFEST_SCHEMA_V2
    allowed_keys = _V2_ENTRY_KEYS if is_v2 else _V1_ENTRY_KEYS
    raw_stages = raw.get("stages")
    if not isinstance(raw_stages, list) or not raw_stages:
        raise StageManifestError(f"{manifest_path} must declare a non-empty [[stages]] list")

    entries: list[StageEntry] = []
    seen_ids: list[str] = []
    for index, raw_stage in enumerate(raw_stages, start=1):
        unknown_keys = sorted(set(raw_stage) - allowed_keys)
        if unknown_keys:
            message = f"{manifest_path} stage {index} has unknown keys {unknown_keys} under schema {schema!r}"
            v2_only = sorted(set(unknown_keys) & _V2_ENTRY_KEYS)
            if v2_only:
                message += f"; declare schema {STAGE_MANIFEST_SCHEMA_V2!r} to use {v2_only}"
            raise StageManifestError(message)
        stage_id = raw_stage.get("id")
        if not isinstance(stage_id, str) or STAGE_ID_PATTERN.match(stage_id) is None:
            raise StageManifestError(
                f"{manifest_path} stage {index} has id {stage_id!r}; a stage id must match {STAGE_ID_PATTERN.pattern}"
            )
        if _LEGACY_LABEL_SHAPE.match(stage_id):
            raise StageManifestError(
                f"{manifest_path} stage {index} has id {stage_id!r}, the legacy stage{{N}} label shape; "
                "that shape is reserved for integer references"
            )
        # Before the legacy check, which therefore never sees a retired id.
        if stage_id in RETIRED_STAGE_IDS:
            raise StageManifestError(f"{manifest_path} stage {index}: stage id {retired_stage_id_message(stage_id)}")
        config_file = raw_stage.get("config")
        if not isinstance(config_file, str) or not (model_dir / config_file).is_file():
            raise StageManifestError(f"{manifest_path} stage {stage_id!r}: config file {config_file!r} not found")
        legacy_number = raw_stage.get("legacy_number")
        if legacy_number is not None and (isinstance(legacy_number, bool) or not isinstance(legacy_number, int)):
            raise StageManifestError(f"{manifest_path} stage {stage_id!r}: legacy_number must be an integer or absent")
        warm_start_from = raw_stage.get("warm_start_from")
        if warm_start_from is not None:
            if not isinstance(warm_start_from, str):
                raise StageManifestError(f"{manifest_path} stage {stage_id!r}: warm_start_from must be a stage id")
            if warm_start_from == stage_id:
                raise StageManifestError(f"{manifest_path} stage {stage_id!r} warm-starts from itself")
            if warm_start_from in RETIRED_STAGE_IDS:
                raise StageManifestError(
                    f"{manifest_path} stage {stage_id!r}: warm_start_from {retired_stage_id_message(warm_start_from)}"
                )
            if warm_start_from not in seen_ids:
                raise StageManifestError(
                    f"{manifest_path} stage {stage_id!r}: warm_start_from {warm_start_from!r} must name an EARLIER "
                    f"entry (declared so far: {seen_ids})"
                )
        deliverable = raw_stage.get("deliverable", False)
        if not isinstance(deliverable, bool):
            raise StageManifestError(f"{manifest_path} stage {stage_id!r}: deliverable must be a boolean")
        recipe = raw_stage.get("recipe")
        if recipe is not None and (not isinstance(recipe, str) or STAGE_ID_PATTERN.match(recipe) is None):
            raise StageManifestError(
                f"{manifest_path} stage {stage_id!r}: recipe label {recipe!r} must match {STAGE_ID_PATTERN.pattern}"
            )
        if recipe in RETIRED_RECIPE_LABELS:
            raise StageManifestError(
                f"{manifest_path} stage {stage_id!r}: recipe label {retired_recipe_label_message(recipe)}"
            )
        elif recipe in RETIRED_STAGE_IDS:
            # resolve_behavior refuses a retired id before it reads labels, so such a label never resolves.
            raise StageManifestError(
                f"{manifest_path} stage {stage_id!r}: recipe label {retired_stage_id_message(recipe)}"
            )
        entries.append(
            StageEntry(
                id=stage_id,
                position=index,
                config_file=config_file,
                legacy_number=legacy_number,
                warm_start_from=warm_start_from,
                deliverable=deliverable,
                recipe=recipe,
            )
        )
        seen_ids.append(stage_id)

    ids = [entry.id for entry in entries]
    if len(set(ids)) != len(ids):
        raise StageManifestError(f"{manifest_path} declares duplicate stage ids: {ids}")
    legacy_numbers = [entry.legacy_number for entry in entries if entry.legacy_number is not None]
    if len(set(legacy_numbers)) != len(legacy_numbers):
        raise StageManifestError(f"{manifest_path} declares duplicate legacy numbers: {legacy_numbers}")
    for entry in entries:
        if entry.legacy_number is not None:
            expected = LEGACY_STAGE_IDS.get(entry.legacy_number)
            if expected != entry.id:
                raise StageManifestError(
                    f"{manifest_path}: legacy number {entry.legacy_number} {_legacy_meaning(expected)}, "
                    f"not {entry.id!r} — a legacy claim must not rewrite history"
                )
    declared_legacy = [entry.legacy_number for entry in entries if entry.legacy_number is not None]
    if declared_legacy != sorted(declared_legacy):
        raise StageManifestError(
            f"{manifest_path}: legacy stages must appear in their historical order "
            "(new stages may be inserted between them, never reorder them)"
        )
    # resolve_behavior reads a name as a label first, so a label equal to a
    # stage id would shadow that id unless the label resolves to that very
    # stage: the deepest deliverable carrying it must be the node with that id
    # (decision D-D38; ``stance`` on the stance node).  Then the label and the
    # id name one node, and every other overlap is refused.
    labels = {entry.recipe for entry in entries if entry.recipe is not None}
    colliding: list[str] = []
    for label in sorted(labels & set(ids)):
        labelled = [entry for entry in entries if entry.recipe == label and entry.deliverable]
        if not labelled or labelled[-1].id != label:
            colliding.append(label)
    if colliding:
        raise StageManifestError(
            f"{manifest_path}: recipe label collides with a stage id: {colliding} "
            "(a label may equal a stage id only when it resolves to that stage, decision D-D38; "
            "a behavior name must resolve to exactly one thing)"
        )
    if is_v2:
        # Model-free readers map these ids through LEGACY_STAGE_IDS no
        # matter what the manifest says; the manifest must agree.
        numbered_ids = {stage_id: number for number, stage_id in LEGACY_STAGE_IDS.items()}
        for entry in entries:
            if entry.id in numbered_ids and entry.legacy_number is None:
                raise StageManifestError(
                    f"{manifest_path} stage {entry.id!r} is a numbered reserved id and must declare "
                    f"legacy_number = {numbered_ids[entry.id]}"
                )
        if not any(entry.deliverable for entry in entries):
            raise StageManifestError(
                f"{manifest_path} declares no deliverable stage; a v2 manifest must have at least one node to publish"
            )
    else:
        entries = _derive_legacy_edges(entries)
    return StageManifest(model_id=None, stages=tuple(entries), schema=schema)


def stage_display_name(ref: "int | str", configured_name: "str | None" = None) -> str:
    """Readable stage name, including the historical ``balance`` alias.

    This formats presentation only. Stage references, directory names and
    recipe labels keep their existing identities (``stance`` is both the
    stance node's id and its recipe label, decision D-D38; ``recover``, where
    a model has it, is the recovery node's label, whose chain is stance ->
    recovery).
    """
    if configured_name:
        name = configured_name
    elif isinstance(ref, int) or (isinstance(ref, str) and ref.isdigit()):
        name = LEGACY_STAGE_IDS.get(int(ref), f"stage {ref}")
    else:
        name = ref
    if name.casefold() == "balance":
        name = "stance"
    return name.replace("_", " ").title()


def stage_label(ref: "int | str") -> str:
    """Canonical artifact/directory label for a stage reference.

    Legacy integers keep their historical ``stage{N}`` form so every
    existing path, artifact, and consumer stays valid; semantic ids are
    their own label (a recovery run writes ``recovery_final.zip`` under a
    ``recovery_*`` directory, never a fabricated number; an open id such as
    ``follow_direction`` labels ``follow_direction_final.zip`` the same way).

    Model-free, so this validates SHAPE only (:data:`STAGE_ID_PATTERN`,
    never the ``stage{N}`` shape): membership in a model's manifest is
    enforced by every caller's earlier resolution — ``train()`` and
    ``evaluate()`` resolve the stage through the manifest before any label
    is written, and the reporting and notebook call sites are
    reached only through them.
    """
    if isinstance(ref, bool) or not isinstance(ref, (int, str)):
        raise StageManifestError(f"invalid stage reference {ref!r}")
    if isinstance(ref, int):
        return f"stage{ref}"
    if STAGE_ID_PATTERN.match(ref) is None:
        raise StageManifestError(f"invalid stage reference {ref!r}: a stage id must match {STAGE_ID_PATTERN.pattern}")
    if _LEGACY_LABEL_SHAPE.match(ref):
        raise StageManifestError(
            f"invalid stage reference {ref!r}: the stage{{N}} label shape is reserved for legacy integers"
        )
    return ref


def resolve_stage_key(model_id: ModelId, key: "int | str") -> StageEntry:
    """Resolve a stage reference as serialized artifacts spell it.

    JSON object keys and CSV cells force every reference through a string,
    so the decimal spelling of a legacy number (``"2"``) means the same
    stage the integer ``2`` always has — the legacy number, never the
    position (module docstring).  Semantic ids — reserved or open — and
    in-memory references pass through :meth:`StageManifest.resolve`.
    Everything else — booleans, empty strings, non-decimal non-id strings —
    fails closed with :class:`StageManifestError`.
    """
    manifest = load_stage_manifest(model_id)
    if isinstance(key, str) and key.isdigit():
        return manifest.by_legacy_number(int(key))
    return manifest.resolve(key)


def stage_dirname(model_id: ModelId, ref: "int | str") -> str:
    """Stage DIRECTORY name for new run artifacts: ``{position:02d}_{id}``.

    Adopted 2026-08-20 (project decision): stage directories inside a run
    are named ``01_stance``, ``02_recovery``, ``03_locomotion``,
    ``04_behavior`` so a run's folders sort in curriculum order and say
    what they trained.  An open id follows the same form
    (``05_follow_direction``).  Two rules keep this safe against the
    no-silent-renumbering invariant:

    * The **id suffix is the key**. Anything that aggregates across runs
      joins on the id — the numeric prefix is display and provenance,
      never identity, because a stage's position may move when a future
      stage is inserted while its id never does.
    * The prefix records the stage's position **when the run happened** (a
      run directory is a snapshot); old runs keep their recorded layouts,
      and readers accept every generation (see
      ``stage_dir_candidates``). Deliberately NOT ``stage{position}``:
      ``stage2`` already means locomotion to every pre-manifest artifact,
      and a ``stage2_recovery`` directory would reintroduce through the
      filesystem exactly the renumbering hazard the manifest exists to
      prevent.

    File-level prefixes (checkpoint names, ``*_final`` artifacts, videos)
    deliberately stay on :func:`stage_label` — they live inside the stage
    directory, where the position would be redundant.
    """
    entry = load_stage_manifest(model_id).resolve(ref)
    return f"{entry.position:02d}_{entry.id}"


def stage_dir_candidates(model_id: ModelId, ref: "int | str") -> "tuple[str, ...]":
    """Every directory name this stage has ever been written under.

    Newest first: the position-prefixed form for runs from 2026-08-20 on,
    then the :func:`stage_label` form every earlier run used
    (``stage{N}`` for legacy integers, the bare id for semantic stages —
    an open id, which postdates that layout, still lists its bare form so
    a reader that probes every candidate stays uniform).  Readers that
    locate a stage inside an existing run directory should take the first
    candidate that exists.
    """
    entry = load_stage_manifest(model_id).resolve(ref)
    labels = [f"{entry.position:02d}_{entry.id}"]
    if entry.legacy_number is not None:
        labels.append(f"stage{entry.legacy_number}")
    labels.append(entry.id)
    seen: list[str] = []
    for label in labels:
        if label not in seen:
            seen.append(label)
    return tuple(seen)


def find_stage_dir(run_path: "Path | str", stage: "int | str") -> "Path":
    """Locate a stage's directory inside an existing run, any generation.

    Model-free on purpose — bundle readers often hold only a run path
    and a stage reference. Tries the layouts in age order: the historical
    exact name (``stage{N}`` for legacy integers, the bare id for semantic
    stages), then the position-prefixed ``NN_{id}`` form new runs write
    (matched by glob, because the position prefix depends on the model's
    manifest at run time; the glob is exact after the prefix, so
    ``follow_direction`` never matches ``06_follow_direction_speed``).
    Returns the first directory that exists; when none does, returns the
    historical name so callers' missing-file errors keep reading the way
    they always have.  A folder named with a retired stage id is never
    found; :func:`retired_stage_dir_note` explains it (decision D-D82 (5)).
    """
    root = Path(run_path)
    if isinstance(stage, int) and not isinstance(stage, bool):
        legacy_name = f"stage{stage}"
        stage_id = LEGACY_STAGE_IDS.get(stage)
    elif isinstance(stage, str):
        legacy_name = stage
        stage_id = stage
    else:
        raise StageManifestError(f"invalid stage reference {stage!r}")
    exact = root / legacy_name
    if exact.is_dir():
        return exact
    if stage_id is not None:
        matches = sorted(root.glob(f"[0-9][0-9]_{stage_id}"))
        for match in matches:
            if match.is_dir():
                return match
    return exact


def stage_ref_from_dirname(name: str, *, model_id: "ModelId | None" = None) -> "int | str | None":
    """The stage reference a run-directory child NAME denotes, or None.

    The one place that recognises every directory generation, replacing the
    hand-rolled ``NN_{id}`` / bare-id checks that treated the reserved four
    as the complete vocabulary:

    * ``stage{N}`` with N in :data:`LEGACY_STAGE_IDS` -> N (universal: the
      legacy token means the same stage for every model; ``stage4`` is
      nothing).
    * ``NN_{id}`` (:func:`stage_dirname`) -> the id's reference.  With no
      *model_id* only the :data:`RESERVED_STAGE_IDS` are recognised (a
      numbered one as its legacy int, ``recovery`` as itself) — an
      ``NN_<word>`` directory on some path cannot claim to be a stage
      without a manifest to vouch for it (decision D-A12).  With *model_id*,
      any id that model's manifest declares (legacy int when numbered,
      else the id); an id the manifest does not declare -> None.
    * a bare id (the 20260819 layout, which predates every open id) -> only
      a reserved id, and with *model_id* only one that model declares —
      deliberately closed, so ``models`` / ``replays`` / ``ancestors`` are
      never read as stages.
    * anything else -> None.

    A :class:`StageManifestError` from loading *model_id*'s manifest is not
    swallowed.  A name built on a retired stage id (:data:`RETIRED_STAGE_IDS`)
    is None, as no reader accepts both names (decision D-D82 (6));
    :func:`retired_stage_dir_message` says why it does not resolve.
    """
    if not isinstance(name, str):
        return None
    if _LEGACY_LABEL_SHAPE.match(name):
        number = int(name[len("stage") :])
        return number if number in LEGACY_STAGE_IDS and name == f"stage{number}" else None
    prefixed = _POSITION_PREFIXED_DIRNAME.match(name)
    if prefixed:
        stage_id = prefixed.group("id")
    elif STAGE_ID_PATTERN.match(name) is not None and name in RESERVED_STAGE_IDS:
        stage_id = name
    else:
        return None
    if _LEGACY_LABEL_SHAPE.match(stage_id):
        return None
    if model_id is None:
        if stage_id not in RESERVED_STAGE_IDS:
            return None
        for number, legacy_id in LEGACY_STAGE_IDS.items():
            if legacy_id == stage_id:
                return number
        return stage_id
    for entry in load_stage_manifest(model_id).stages:
        if entry.id == stage_id:
            return entry.reference
    return None


#: train()'s single-stage directory suffix (``01_stance_20261201_120000``),
#: which comes off before a folder name is read, as evaluation strips it.
_RUN_TIMESTAMP_SUFFIX = re.compile(r"_\d{8}_\d{6}$")


def _retired_stage_dirname(name: str) -> "str | None":
    """The retired stage id a run-directory child NAME is named with, or None.

    ``NN_<id>`` (:func:`stage_dirname`), the same with train()'s timestamp,
    or a bare ``<id>`` (the 20260819 layout).
    """
    candidate = _RUN_TIMESTAMP_SUFFIX.sub("", name)
    prefixed = _POSITION_PREFIXED_DIRNAME.match(candidate)
    stage_id = prefixed.group("id") if prefixed else candidate
    return stage_id if stage_id in RETIRED_STAGE_IDS else None


def _retired_stage_folder_message(shown: str, stage_id: str) -> str:
    return (
        f"folder {shown!r} predates the rename of its stage id, so it does not resolve: "
        f"{_retirement_history(_retirement_hops(RETIRED_STAGE_IDS, stage_id))}; "
        "results saved under a retired stage id are not migrated"
    )


def retired_stage_dir_message(name: str) -> "str | None":
    """Why a folder named with a retired stage id does not resolve, or None for any other name.

    For ``01_stance`` once decision D-D82 retires ``stance`` it reads
    ``"folder '01_stance' predates the rename of its stage id, so it does
    not resolve: 'stance' was renamed to 'hold' (decision D-D82); results
    saved under a retired stage id are not migrated"`` (decision D-D82 (5)).
    Callers use it after their own lookup failed: :func:`stage_ref_from_dirname`
    still returns None for such a name and :func:`find_stage_dir` never finds
    it, as no reader accepts both names (decision D-D82 (6)).
    """
    if not isinstance(name, str):
        return None
    stage_id = _retired_stage_dirname(name)
    return None if stage_id is None else _retired_stage_folder_message(name, stage_id)


def retired_stage_dir_note(run_path: "Path | str", stage: "int | str", *, within: "str | None" = None) -> "str | None":
    """For a run with no folder for *stage*, why a folder named with *stage*'s retired id does not resolve.

    The :func:`retired_stage_dir_message` of the first child of *run_path*,
    in sorted order, that is a directory named with a retired id whose
    pointer ends at *stage*'s id (an integer maps through
    :data:`LEGACY_STAGE_IDS`); None when there is none.  With *within*
    (``"ancestors"``), the children of ``run_path / within`` are read and the
    folder is named ``within/<name>``.  Model-free, as :func:`find_stage_dir`
    is; the caller has already found no folder for *stage*.  An unreadable
    directory gives None.
    """
    if isinstance(stage, bool):
        return None
    stage_id = LEGACY_STAGE_IDS.get(stage) if isinstance(stage, int) else stage
    if not isinstance(stage_id, str) or not RETIRED_STAGE_IDS:
        return None
    root = Path(run_path) / within if within is not None else Path(run_path)
    try:
        children = sorted(child for child in root.iterdir() if child.is_dir())
    except OSError:
        return None
    for child in children:
        old = _retired_stage_dirname(child.name)
        if old is not None and _retirement_hops(RETIRED_STAGE_IDS, old)[-1][1] == stage_id:
            shown = f"{within}/{child.name}" if within is not None else child.name
            return _retired_stage_folder_message(shown, old)
    return None
