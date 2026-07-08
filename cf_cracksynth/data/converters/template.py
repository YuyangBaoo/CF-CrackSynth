from __future__ import annotations

from pathlib import Path

from cf_cracksynth.data.converters._crack_common import convert_paired_crack_dataset


def convert(dataset: dict, root: Path, force: bool = False) -> None:
    """Dataset converter template.

    Prefer the shared crack converter when a dataset can be represented as
    image-label pairs. If a dataset has unusual annotation encoding, keep this
    entrypoint but customize only the raw parsing or mask decoding step.
    """
    convert_paired_crack_dataset(dataset=dataset, root=root, force=force)


