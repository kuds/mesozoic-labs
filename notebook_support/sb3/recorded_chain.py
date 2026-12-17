"""Read the stages a notebook run can publish or repair, without changing the run."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from environments.shared.model_id import ModelId
from environments.shared.result_bundle import (
    ANCESTOR_RECORD_NAME,
    ANCESTORS_DIRNAME,
    GATE_VERDICT_FILENAME,
    read_gate_verdict,
)
from environments.shared.run_layout import RunLayout, stage_file
from environments.shared.stage_manifest import StageEntry, StageManifest, stage_dir_candidates


@dataclass(frozen=True)
class RecordedStage:
    entry: StageEntry
    directory: Path
    ancestor_record: Path
    reused: bool
    verdict: dict[str, Any] | None


@dataclass(frozen=True)
class RecordedChain:
    """Read a resolved chain in training order. Its final entry is always the requested target."""

    layout: RunLayout
    model_id: ModelId
    manifest: StageManifest
    chain: Sequence[StageEntry]

    def _directories(self, entry: StageEntry) -> tuple[Path, ...]:
        root = self.layout.stages_dir
        return tuple(root / name for name in stage_dir_candidates(self.model_id, entry.reference))

    def has_nodes(self) -> bool:
        """A wrong run id can open an empty directory in a fresh runtime."""
        return (self.layout.run_dir / ANCESTORS_DIRNAME).is_dir() or any(
            path.is_dir() for entry in self.manifest.stages for path in self._directories(entry)
        )

    def walk(self) -> Iterator[RecordedStage]:
        """Yield through the first failure, letting each caller decide how to handle a missing verdict.

        The chain loop can reuse an ancestor despite a local verdict beside its
        record. The target always requires its own verdict (decision D-A18).
        """
        for entry in self.chain:
            candidates = self._directories(entry)
            directory = next((path for path in candidates if path.is_dir()), candidates[0])
            record = self.layout.run_dir / ANCESTORS_DIRNAME / entry.id / ANCESTOR_RECORD_NAME
            reused = entry.id != self.chain[-1].id and record.is_file()
            with self.layout.reading_stages():
                verdict = None if reused else read_gate_verdict(directory)
            yield RecordedStage(entry, directory, record, reused, verdict)
            if verdict is not None and not verdict["passed"]:
                break

    def omitted_verdict(self, records: Sequence[RecordedStage], behavior: str) -> str | None:
        """Explain the first judged node publication would drop, including manual stages."""
        represented = {node.entry.id for node in records if node.reused or node.verdict is not None}
        unjudged = {node.entry.id for node in records if not node.reused and node.verdict is None}
        with self.layout.reading_stages():
            for entry in self.manifest.stages:
                if entry.id in represented:
                    continue
                for directory in self._directories(entry):
                    path = stage_file(directory, GATE_VERDICT_FILENAME)
                    if path.is_file():
                        if entry.id in unjudged:
                            reason = "the verdict is in a different directory from the one selected for this stage"
                        elif entry in self.chain:
                            reason = f"it lies below {records[-1].entry.id!r}, whose verdict FAILED, where the chain loop stops"
                        else:
                            reason = f"it is not on the chain of BEHAVIOR={behavior!r} ({' -> '.join(node.id for node in self.chain)})"
                        return f"{entry.id!r} is judged in run {self.layout.run_dir.name!r} ({path}), and {reason}"
        return None
