"""Reproducible dataset audit, decode validation, and exact/near-duplicate detection.

Implements Section 4.1 & 4.2 of the Frozen Research Flow (v2):
- Audits all files in `data/raw/`, separating metadata (`pageInfo.txt`),
  primary supported formats (`JPG/JPEG/PNG/WEBP`), and other formats.
- Decodes every candidate image with Pillow (+ EXIF orientation) to exclude
  corrupted or unreadable files.
- Computes SHA-256 exact hashes and 64-bit perceptual difference hashes (dHash)
  to identify exact and near-duplicate groups for leakage-aware group splitting.
- Writes a reproducible report to `data/metadata/dataset_audit.json`.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps

from src.features.extract_features import VALID_IMAGE_EXTENSIONS


def _compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash)."""
    resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
    gray = img.convert("L").resize((hash_size + 1, hash_size), resample=resample)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def _hamming_distance(h1: int, h2: int) -> int:
    return bin(h1 ^ h2).count("1")


def audit_dataset(
    root_dir: str | Path = "data/raw",
    mapping_file: str | Path = "data/metadata/class_mapping.json",
    output_json: str | Path = "data/metadata/dataset_audit.json",
    near_dup_threshold: int = 4,
) -> Dict[str, Any]:
    """Run full decode and duplicate audit and save JSON manifest."""
    root = Path(root_dir)
    with open(mapping_file, "r", encoding="utf-8") as f:
        class_mapping: Dict[str, int] = json.load(f)

    total_files_on_disk = 0
    metadata_files = 0
    other_format_files: List[str] = []
    corrupted_files: List[Dict[str, str]] = []
    valid_records: List[Dict[str, Any]] = []
    per_class_counts: Dict[str, int] = {k: 0 for k in class_mapping}

    for class_name in sorted(os.listdir(root)):
        if class_name.startswith("."):
            continue
        class_path = root / class_name
        if not class_path.is_dir() or class_name not in class_mapping:
            continue

        for file_name in sorted(os.listdir(class_path)):
            if file_name.startswith("."):
                continue
            full_path = class_path / file_name
            if not full_path.is_file():
                continue
            total_files_on_disk += 1

            if file_name.lower() == "pageinfo.txt" or full_path.suffix.lower() == ".txt":
                metadata_files += 1
                continue

            ext = full_path.suffix.lower()
            if ext not in VALID_IMAGE_EXTENSIONS:
                other_format_files.append(str(full_path))
                continue

            try:
                with Image.open(full_path) as img:
                    img = ImageOps.exif_transpose(img)
                    if img.mode == "P" and "transparency" in img.info:
                        img = img.convert("RGBA")
                    img = img.convert("RGB")
                    w, h = img.size
                    dhash = _compute_dhash(img)
                sha256 = _compute_sha256(full_path)
                valid_records.append(
                    {
                        "image_path": str(full_path),
                        "class_name": class_name,
                        "label": int(class_mapping[class_name]),
                        "width": int(w),
                        "height": int(h),
                        "extension": ext,
                        "sha256": sha256,
                        "dhash": dhash,
                    }
                )
                per_class_counts[class_name] += 1
            except Exception as exc:
                corrupted_files.append({"path": str(full_path), "error": str(exc)})

    # Group exact & near duplicates via Union-Find
    n = len(valid_records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    exact_dup_pairs = 0
    near_dup_pairs = 0
    sha_map: Dict[str, int] = {}
    for i, rec in enumerate(valid_records):
        s = rec["sha256"]
        if s in sha_map:
            union(sha_map[s], i)
            exact_dup_pairs += 1
        else:
            sha_map[s] = i

    dhashes = [r["dhash"] for r in valid_records]
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            if _hamming_distance(dhashes[i], dhashes[j]) <= near_dup_threshold:
                union(i, j)
                near_dup_pairs += 1

    group_map: Dict[int, List[int]] = {}
    for i in range(n):
        root_id = find(i)
        group_map.setdefault(root_id, []).append(i)

    # Assign contiguous group IDs and record multi-image duplicate clusters
    dup_clusters: List[List[str]] = []
    for gid, indices in enumerate(group_map.values()):
        for idx in indices:
            valid_records[idx]["group_id"] = gid
        if len(indices) > 1:
            dup_clusters.append([valid_records[idx]["image_path"] for idx in indices])

    # Strip raw int dhash to hex string for JSON readability
    for rec in valid_records:
        rec["dhash"] = f"{rec['dhash']:016x}"

    report = {
        "summary": {
            "total_files_on_disk": total_files_on_disk,
            "metadata_txt_files": metadata_files,
            "other_format_files_excluded": len(other_format_files),
            "corrupted_files_excluded": len(corrupted_files),
            "valid_primary_images": len(valid_records),
            "unique_visual_groups": len(group_map),
            "duplicate_clusters_found": len(dup_clusters),
            "exact_duplicate_pairs": exact_dup_pairs,
            "near_duplicate_pairs": near_dup_pairs,
            "per_class_valid_counts": per_class_counts,
        },
        "other_format_files": other_format_files,
        "corrupted_files": corrupted_files,
        "duplicate_clusters": dup_clusters,
        "records": valid_records,
    }

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(
        f"Audit complete: {len(valid_records)} valid primary images "
        f"(excluded {len(other_format_files)} other-format, {len(corrupted_files)} corrupted, "
        f"found {len(dup_clusters)} duplicate clusters) -> {output_json}"
    )
    return report


if __name__ == "__main__":
    audit_dataset()
