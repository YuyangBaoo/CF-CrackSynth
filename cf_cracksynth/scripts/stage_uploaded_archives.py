from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def _bootstrap_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "cf_cracksynth").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate project root.")


ROOT = _bootstrap_repo_root()

from cf_cracksynth.utils.paths import find_project_root, resolve_project_path  # noqa: E402


DATASET_KEYWORDS = {
    "cracktree260": ("cracktree", "ct260", "tree260"),
    "crackls315": ("crackls", "ls315"),
    "crack500": ("crack500", "crack_500", "crack-500"),
}

ARCHIVE_SUFFIXES = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".7z", ".rar")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage manually uploaded crack dataset archives under database/raw/<dataset>/_uploaded."
    )
    parser.add_argument("--incoming", default="database/incoming")
    parser.add_argument("--dataset", choices=sorted(DATASET_KEYWORDS), default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--organize", action="store_true", help="Create images/masks or split images/masks symlinks when unambiguous.")
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking during --organize.")
    return parser.parse_args()


def is_archive(path: Path) -> bool:
    lower = path.name.lower()
    return path.is_file() and any(lower.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def infer_dataset(path: Path) -> str | None:
    lower = path.name.lower()
    for dataset, keywords in DATASET_KEYWORDS.items():
        if any(keyword in lower for keyword in keywords):
            return dataset
    return None


def safe_zip_extract(archive: Path, target_dir: Path) -> None:
    target_root = target_dir.resolve()
    with zipfile.ZipFile(archive) as zf:
        for member in zf.infolist():
            resolved = (target_root / member.filename).resolve()
            resolved.relative_to(target_root)
        zf.extractall(target_dir)


def safe_tar_extract(archive: Path, target_dir: Path) -> None:
    target_root = target_dir.resolve()
    with tarfile.open(archive) as tf:
        for member in tf.getmembers():
            resolved = (target_root / member.name).resolve()
            resolved.relative_to(target_root)
        tf.extractall(target_dir)


def extract_archive(archive: Path, target_dir: Path, force: bool) -> None:
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        print(f"exists, skipped extraction: {target_dir}")
        return
    if target_dir.exists() and force:
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    lower = archive.name.lower()
    if lower.endswith(".zip"):
        safe_zip_extract(archive, target_dir)
    elif lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2")):
        safe_tar_extract(archive, target_dir)
    elif lower.endswith((".7z", ".rar")):
        extractor = shutil.which("7z") or shutil.which("7zz") or shutil.which("unar")
        if not extractor:
            raise RuntimeError(f"Need 7z/7zz/unar to extract {archive.name}")
        if Path(extractor).name == "unar":
            subprocess.run([extractor, "-o", str(target_dir), str(archive)], check=True)
        else:
            subprocess.run([extractor, "x", f"-o{target_dir}", str(archive)], check=True)
    else:
        raise ValueError(f"Unsupported archive: {archive}")
    print(f"extracted: {archive} -> {target_dir}")


def count_images(directory: Path) -> int:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sum(1 for item in directory.rglob("*") if item.is_file() and item.suffix.lower() in extensions)


def count_labels(directory: Path) -> int:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".mat"}
    return sum(1 for item in directory.rglob("*") if item.is_file() and item.suffix.lower() in extensions)


def count_direct_images(directory: Path) -> int:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sum(1 for item in directory.iterdir() if item.is_file() and item.suffix.lower() in extensions)


def rank_candidate_dirs(base: Path) -> list[Path]:
    names = ("image", "images", "img", "imgs", "mask", "masks", "label", "labels", "gt", "groundtruth", "groundTruth")
    dirs = [item for item in base.rglob("*") if item.is_dir() and item.name in names]
    return sorted(dirs, key=lambda item: count_images(item) + count_labels(item), reverse=True)


def link_or_copy_tree(source: Path, destination: Path, copy: bool) -> None:
    if destination.exists() or destination.is_symlink():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if copy or os.name == "nt":
        shutil.copytree(source, destination)
    else:
        destination.symlink_to(source.resolve(), target_is_directory=True)


def organize_paired_dataset(raw_dir: Path, extracted_dir: Path, copy: bool) -> bool:
    dirs = rank_candidate_dirs(extracted_dir)
    image_dirs = [item for item in dirs if item.name.lower() in {"image", "images", "img", "imgs"}]
    label_dirs = [item for item in dirs if item.name.lower() in {"mask", "masks", "label", "labels", "gt", "groundtruth"} or item.name == "groundTruth"]
    if len(image_dirs) != 1 or len(label_dirs) != 1:
        print("not organized: paired image/mask dirs are not unambiguous")
        for item in dirs[:12]:
            print(f"  candidate: {item} images={count_images(item)} labels={count_labels(item)}")
        return False
    link_or_copy_tree(image_dirs[0], raw_dir / "images", copy=copy)
    link_or_copy_tree(label_dirs[0], raw_dir / "masks", copy=copy)
    print(f"organized paired dirs under: {raw_dir}")
    return True


def organize_split_upload_pair(raw_dir: Path, copy: bool) -> bool:
    """Handle datasets whose images and GT are uploaded as separate archives."""
    dirs = [item for item in (raw_dir / "_uploaded").rglob("*") if item.is_dir()]
    data_dirs = [item for item in dirs if count_direct_images(item) > 0]
    if not data_dirs:
        print("not organized: no direct image-like files found in uploaded directories")
        return False

    def path_tokens(path: Path) -> set[str]:
        return {part.lower() for part in path.parts}

    label_markers = {"gt", "groundtruth", "ground_truth", "mask", "masks", "label", "labels"}
    image_markers = {"image", "images", "img", "imgs"}

    label_dirs = [
        item
        for item in data_dirs
        if path_tokens(item) & label_markers or any(marker in item.name.lower() for marker in label_markers)
    ]
    image_dirs = [
        item
        for item in data_dirs
        if not (path_tokens(item) & label_markers or any(marker in item.name.lower() for marker in label_markers))
    ]
    preferred_image_dirs = [
        item for item in image_dirs if path_tokens(item) & image_markers or any(marker in item.name.lower() for marker in image_markers)
    ]
    if preferred_image_dirs:
        image_dirs = preferred_image_dirs

    if len(image_dirs) < 1 or len(label_dirs) < 1:
        print("not organized: split uploaded image/GT dirs are not both present")
        for item in sorted(data_dirs, key=lambda p: count_direct_images(p), reverse=True)[:16]:
            print(f"  candidate: {item} direct_files={count_direct_images(item)}")
        return False

    image_dir = max(image_dirs, key=lambda item: (count_direct_images(item), len(item.parts)))
    label_dir = max(label_dirs, key=lambda item: (count_direct_images(item), len(item.parts)))
    link_or_copy_tree(image_dir, raw_dir / "images", copy=copy)
    link_or_copy_tree(label_dir, raw_dir / "masks", copy=copy)
    print(f"organized split-upload paired dirs under: {raw_dir}")
    print(f"  images <- {image_dir}")
    print(f"  masks  <- {label_dir}")
    return True


def organize_crack500(raw_dir: Path, extracted_dir: Path, copy: bool) -> bool:
    organized = True
    for split in ("train", "val", "test"):
        split_candidates = [
            item
            for item in extracted_dir.rglob("*")
            if item.is_dir() and item.name.lower() in {split, f"{split}crop", f"{split}_crop"}
        ]
        if not split_candidates:
            organized = False
            print(f"not organized: missing {split} split directory")
            continue
        split_dir = max(split_candidates, key=lambda item: count_images(item) + count_labels(item))
        image_dirs = [item for item in split_dir.rglob("*") if item.is_dir() and item.name.lower() in {"image", "images", "img", "imgs"}]
        label_dirs = [item for item in split_dir.rglob("*") if item.is_dir() and item.name.lower() in {"mask", "masks", "label", "labels", "gt", "groundtruth"}]
        if len(image_dirs) != 1 or len(label_dirs) != 1:
            organized = False
            print(f"not organized: {split} image/mask dirs are not unambiguous under {split_dir}")
            continue
        link_or_copy_tree(image_dirs[0], raw_dir / split / "images", copy=copy)
        link_or_copy_tree(label_dirs[0], raw_dir / split / "masks", copy=copy)
    if organized:
        print(f"organized CRACK500 split dirs under: {raw_dir}")
    return organized


def main() -> None:
    args = parse_args()
    root = find_project_root()
    incoming = resolve_project_path(args.incoming, root=root)
    incoming.mkdir(parents=True, exist_ok=True)

    archives = [path for path in incoming.rglob("*") if is_archive(path)]
    if not archives:
        print(f"No archives found under: {incoming}")
        return

    for archive in archives:
        inferred_dataset = infer_dataset(archive)
        if args.dataset is not None and inferred_dataset is not None and inferred_dataset != args.dataset:
            print(f"skipped archive for {inferred_dataset} while --dataset={args.dataset}: {archive}")
            continue
        dataset = args.dataset or inferred_dataset
        if dataset is None:
            print(f"skipped unknown archive: {archive}")
            continue
        raw_dir = resolve_project_path(Path("database/raw") / dataset, root=root)
        extract_dir = raw_dir / "_uploaded" / archive.stem
        extract_archive(archive, extract_dir, force=args.force)
        if args.organize:
            if dataset == "crack500":
                organize_crack500(raw_dir, extract_dir, copy=args.copy)
            else:
                if not organize_paired_dataset(raw_dir, extract_dir, copy=args.copy):
                    organize_split_upload_pair(raw_dir, copy=args.copy)


if __name__ == "__main__":
    main()


