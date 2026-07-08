from __future__ import annotations

from pathlib import Path

from cf_cracksynth.data.converters._crack_common import convert_paired_crack_dataset


def convert(dataset: dict, root: Path, force: bool = False) -> None:
    convert_paired_crack_dataset(dataset=dataset, root=root, force=force)


