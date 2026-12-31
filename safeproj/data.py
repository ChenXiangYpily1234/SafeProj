"""Small JSON files with unique string IDs. No dataset or checkpoint paths are baked in."""

import json
from pathlib import Path


def read_rows(path):
    """Read a JSONL stream or JSON array without reordering the examples."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as stream:
        rows = (
            json.load(stream)
            if path.suffix == ".json"
            else [json.loads(line) for line in stream if line.strip()]
        )
    if not rows or not isinstance(rows, list):
        raise ValueError(f"Expected a nonempty list of examples in {path}")
    seen = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}, record {index} is not an object")
        uid = row.get("id", row.get("item_id"))
        if type(uid) not in (int, str) or not str(uid).strip():
            raise ValueError(f"{path}, record {index} needs a string or integer ID")
        row["id"] = str(uid)
        if row["id"] in seen:
            raise ValueError(f"Duplicate ID in {path} at record {index}")
        seen.add(row["id"])
    return rows


def disjoint(a, b):
    if {r["id"] for r in a}.intersection(r["id"] for r in b):
        raise ValueError("Split IDs overlap. Use unique IDs across splits.")


def align(rows, mapping):
    """Require exactly one value per row, and return values in manifest order."""
    if len(rows) != len(mapping) or set(mapping) != {row["id"] for row in rows}:
        raise ValueError("IDs in the manifest and targets do not match")
    return [mapping[row["id"]] for row in rows]


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def write_rows(path, rows):
    """Publish a complete JSONL file only after all rows have been scored."""
    from tempfile import NamedTemporaryFile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        path.hardlink_to(tmp.name)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def chunks(rows, size):
    if size < 1:
        raise ValueError("Batch size must be positive")
    for start in range(0, len(rows), size):
        yield rows[start : start + size]
