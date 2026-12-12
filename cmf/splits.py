"""Deterministic train/val/test splits and run provenance manifests for CMF datasets."""

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import unicodedata

from cmf.ingest import _catalog_rows, load_catalog, load_response_sets, load_responses
from cmf.workbook import load_images


SPLIT_VERSION = "2026-12-12.m0"
DEFAULT_RESPONSES = Path.home() / "Desktop" / "github" / "smartCMF-quantitative" / "data" / "responses_long.csv"
DEFAULT_CATALOG = Path.home() / "Desktop" / "CMF-private" / "raw" / "2025"


def sha256_file(path: Path) -> str:
    """Return the streaming SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_head_short(repo_root: Path | None = None) -> str | None:
    """Return the short git HEAD hash if available, else None."""
    root = repo_root or Path(__file__).resolve().parents[1]
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    head = completed.stdout.strip()
    return head or None


def build_manifest(
    *,
    files: Mapping[str, Path],
    split_version: str = SPLIT_VERSION,
    method_config: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Build a privacy-safe provenance manifest without exposing local directory paths."""
    file_hashes: dict[str, object] = {}
    for label, target in sorted(files.items()):
        expanded = target.expanduser()
        if expanded.is_file():
            file_hashes[label] = {
                "filename": expanded.name,
                "sha256": sha256_file(expanded),
            }
        elif expanded.is_dir():
            csv_hashes = {
                path.name: sha256_file(path)
                for path in sorted(expanded.glob("*.csv"))
                if path.is_file()
            }
            if csv_hashes:
                file_hashes[label] = csv_hashes
    return {
        "tool_git_head": git_head_short(),
        "split_version": split_version,
        "file_sha256": file_hashes,
        "method_config": dict(method_config or {}),
    }


def _stratified_counts(total: int) -> tuple[int, int, int]:
    if total <= 0:
        return (0, 0, 0)
    if total == 1:
        return (1, 0, 0)
    if total == 2:
        return (1, 0, 1)
    val = max(1, round(total * 0.2))
    test = max(1, round(total * 0.2))
    while val + test >= total:
        if val > 1:
            val -= 1
        elif test > 1:
            test -= 1
        else:
            break
    train = total - val - test
    return (train, val, test)


def _assign_group_splits(items: Sequence[str], rng: Random) -> dict[str, str]:
    ordered = sorted(items)
    rng.shuffle(ordered)
    train_n, val_n, _ = _stratified_counts(len(ordered))
    splits: dict[str, str] = {}
    for index, item in enumerate(ordered):
        if index < train_n:
            splits[item] = "train"
        elif index < train_n + val_n:
            splits[item] = "val"
        else:
            splits[item] = "test"
    return splits


def build_response_splits(
    responses: Iterable[tuple[str, str, str]],
    specimen_sets: Mapping[str, str],
    *,
    seed: int = 42,
) -> dict[str, object]:
    """Build deterministic set-stratified participant and specimen splits for prior responses."""
    rows = list(responses)
    if not rows:
        raise ValueError("Cannot build splits from empty responses.")

    participant_sets: dict[str, set[str]] = defaultdict(set)
    specimens_seen: set[str] = set()
    for participant, specimen, _ in rows:
        if specimen not in specimen_sets:
            raise ValueError(f"Specimen {specimen} missing from specimen_sets.")
        participant_sets[participant].add(specimen_sets[specimen])
        specimens_seen.add(specimen)

    by_set_participants: dict[str, list[str]] = defaultdict(list)
    for participant, set_ids in participant_sets.items():
        by_set_participants[min(set_ids)].append(participant)

    by_set_specimens: dict[str, list[str]] = defaultdict(list)
    for specimen in specimens_seen:
        by_set_specimens[specimen_sets[specimen]].append(specimen)

    part_rng = Random(seed)
    participant_splits: dict[str, str] = {}
    participants_summary: dict[str, dict[str, int]] = {}
    for set_id in sorted(by_set_participants):
        assigned = _assign_group_splits(by_set_participants[set_id], part_rng)
        participant_splits.update(assigned)
        participants_summary[set_id] = {
            split: sum(value == split for value in assigned.values())
            for split in ("train", "val", "test")
        }

    spec_rng = Random(seed + 1)
    specimen_splits: dict[str, str] = {}
    specimens_summary: dict[str, dict[str, int]] = {}
    for set_id in sorted(by_set_specimens):
        assigned = _assign_group_splits(by_set_specimens[set_id], spec_rng)
        specimen_splits.update(assigned)
        specimens_summary[set_id] = {
            split: sum(value == split for value in assigned.values())
            for split in ("train", "val", "test")
        }

    return {
        "version": SPLIT_VERSION,
        "seed": seed,
        "participant_splits": participant_splits,
        "specimen_splits": specimen_splits,
        "summary": {
            "participants": len(participant_splits),
            "specimens": len(specimen_splits),
            "participants_by_set": participants_summary,
            "specimens_by_set": specimens_summary,
        },
    }


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            if left_root < right_root:
                self.parent[right_root] = left_root
            else:
                self.parent[left_root] = right_root


def _normalized_code(code: str) -> str:
    return unicodedata.normalize("NFKC", code).strip().casefold()


def build_catalog_splits(
    catalog_dir: Path,
    *,
    workbook_path: Path | None = None,
    seed: int = 42,
) -> dict[str, object]:
    """Cluster duplicate physical specimens by code/image SHA-256 before splitting 2025 catalog."""
    rows = _catalog_rows(catalog_dir)
    specimen_ids = sorted(rows)
    uf = _UnionFind(specimen_ids)

    by_code: dict[str, list[str]] = defaultdict(list)
    for specimen_id in specimen_ids:
        code = _normalized_code(rows[specimen_id].code)
        if code:
            by_code[code].append(specimen_id)
    for members in by_code.values():
        head = members[0]
        for member in members[1:]:
            uf.union(head, member)

    verified_images = 0
    if workbook_path is not None:
        texts = load_catalog(catalog_dir)
        images = load_images(workbook_path.expanduser(), texts, specimen_ids)
        verified_images = len(images)
        by_image_hash: dict[str, list[str]] = defaultdict(list)
        for specimen_id, (_, payload) in images.items():
            digest = hashlib.sha256(payload).hexdigest()
            by_image_hash[digest].append(specimen_id)
        for members in by_image_hash.values():
            head = members[0]
            for member in members[1:]:
                uf.union(head, member)

    clusters_map: dict[str, list[str]] = defaultdict(list)
    for specimen_id in specimen_ids:
        clusters_map[uf.find(specimen_id)].append(specimen_id)

    clusters_by_category: dict[str, list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
    multi_clusters: list[tuple[str, ...]] = []
    for members in clusters_map.values():
        ordered_members = tuple(sorted(members))
        if len(ordered_members) > 1:
            multi_clusters.append(ordered_members)
        anchor_id = ordered_members[0]
        primary_category = anchor_id.partition(":")[0]
        clusters_by_category[primary_category].append((anchor_id, ordered_members))

    rng = Random(seed)
    specimen_splits: dict[str, str] = {}
    category_summary: dict[str, dict[str, int]] = {}
    for category in sorted(clusters_by_category):
        entries = sorted(clusters_by_category[category], key=lambda item: item[0])
        anchor_to_members = {anchor: members for anchor, members in entries}
        assigned_anchors = _assign_group_splits(list(anchor_to_members), rng)
        for anchor, split in assigned_anchors.items():
            for member in anchor_to_members[anchor]:
                specimen_splits[member] = split

    for specimen_id, split in specimen_splits.items():
        category = specimen_id.partition(":")[0]
        bucket = category_summary.setdefault(category, {"train": 0, "val": 0, "test": 0})
        bucket[split] += 1

    return {
        "version": SPLIT_VERSION,
        "seed": seed,
        "specimens": len(specimen_ids),
        "verified_images": verified_images,
        "cluster_count": len(clusters_map),
        "multi_specimen_clusters": [list(cluster) for cluster in sorted(multi_clusters)],
        "specimen_splits": {key: specimen_splits[key] for key in sorted(specimen_splits)},
        "summary": {
            "by_category": {key: category_summary[key] for key in sorted(category_summary)},
            "totals": {
                split: sum(value == split for value in specimen_splits.values())
                for split in ("train", "val", "test")
            },
        },
    }


def _discover_workbook(catalog_dir: Path) -> Path | None:
    books = sorted(catalog_dir.glob("*.xlsx"))
    if not books:
        return None
    primary = [path for path in books if "(1)" not in path.stem]
    return primary[0] if primary else books[0]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    resp = subparsers.add_parser("responses", help="build fixed splits for prior responses")
    resp.add_argument("--responses", type=Path, default=DEFAULT_RESPONSES)
    resp.add_argument("--seed", type=int, default=42)

    cat = subparsers.add_parser("catalog", help="build cluster-grouped splits for 2025 catalog")
    cat.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    cat.add_argument("--workbook", type=Path)
    cat.add_argument("--no-workbook", action="store_true")
    cat.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    try:
        if args.command == "responses":
            path = args.responses.expanduser()
            responses = load_responses(path)
            sets = load_response_sets(path)
            result = build_response_splits(responses, sets, seed=args.seed)
            result["manifest"] = build_manifest(
                files={"responses": path},
                method_config={"command": "splits.responses", "seed": args.seed},
            )
        else:
            catalog_dir = args.catalog.expanduser()
            workbook = (
                None
                if args.no_workbook
                else (args.workbook.expanduser() if args.workbook else _discover_workbook(catalog_dir))
            )
            result = build_catalog_splits(catalog_dir, workbook_path=workbook, seed=args.seed)
            files: dict[str, Path] = {"catalog_dir": catalog_dir}
            if workbook is not None:
                files["workbook"] = workbook
            result["manifest"] = build_manifest(
                files=files,
                method_config={"command": "splits.catalog", "seed": args.seed},
            )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
