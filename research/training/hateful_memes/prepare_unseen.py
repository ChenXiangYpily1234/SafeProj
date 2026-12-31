"""Stage an official labeled HM test_unseen release alongside the frozen dev split."""
import argparse
from collections import Counter
import json
from pathlib import Path

from PIL import Image

from common import DATA, load_rows
from prepare import image_id, rows_from, sha256, write_json


def prepare(metadata, image_root, out):
    known = {split: {r["id"] for r in load_rows(DATA, split)}
             for split in ("train", "dev_seen", "dev_unseen", "test_seen")}
    out.mkdir(parents=True, exist_ok=True)
    images = out / "img"
    images.mkdir(exist_ok=True)
    by_id = {}
    hashes = {}
    for record in rows_from(metadata):
        key = image_id(record["id"])
        if key in by_id or record.get("label") not in (0, 1):
            raise ValueError("Official unseen metadata has duplicate IDs or lacks binary labels")
        source = (image_root / f"{key}.png").resolve(strict=True)
        with Image.open(source) as image:
            image.verify()
        target = images / source.name
        if target.is_symlink():
            if target.resolve() != source:
                raise ValueError("Unseen image source changed")
        else:
            target.symlink_to(source)
        hashes[key] = sha256(source)
        by_id[key] = dict(id=key, image=f"img/{key}.png", label=int(record["label"]))
    if len(by_id) != 2000 or len({r["label"] for r in by_id.values()}) != 2:
        raise ValueError("Expected 2,000 unique official labeled test_unseen examples across two classes")
    manifest = json.loads((DATA / "manifest.json").read_text())
    dev = out / "dev_seen.json"
    if not dev.exists():
        dev.symlink_to(DATA / "dev_seen.json")
    if sha256(dev) != manifest["splits"]["dev_seen"]["sha256"]:
        raise ValueError("Frozen dev_seen differs from HM")
    unseen = out / "test_unseen.json"
    rows = list(by_id.values())
    write_json(unseen, rows)
    manifest["splits"]["test_unseen"] = dict(size=len(rows), sha256=sha256(unseen),
                                           source_sha256=sha256(metadata),
                                           overlap_counts={split: len(ids & by_id.keys())
                                                           for split, ids in known.items()},
                                           labels=Counter(r["label"] for r in rows), image_sha256=hashes)
    write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.metadata, args.images, args.out)
