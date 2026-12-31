"""Pin ExPO-HM metadata and verify mirrored benchmark images against it."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import requests

from PIL import Image
import pyarrow.parquet as pq

EXPO_REV = "388728efe24790171e38d9932226eeedcd22edfe"
MIRROR = "cs5242-hateful-memes/hateful-memes-data"
MIRROR_REV = "a3b0091dc58efd09d3661335fe0d764ceb839690"
EXTRA_MIRROR = "limjiayi/hateful_memes_expanded"
EXTRA_REV = "9fe4913f7ee6c9a1ddd8f26e5eacbfb3d263782b"
SIZES = {"train": 8500, "dev_seen": 500, "test_seen": 1000, "dev_unseen": 540}


def rows_from(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def image_id(value):
    return f"{int(value):05d}"


def prepare(root, expo):
    revision = subprocess.check_output(["git", "-C", str(expo), "rev-parse", "HEAD"], text=True).strip()
    if revision != EXPO_REV:
        raise ValueError(f"Unexpected ExPO-HM commit: {revision}")
    gt = expo / "data/gt"
    images = root / "img"
    images.mkdir(parents=True, exist_ok=True)
    canonical = root / "expohm"
    canonical.mkdir(exist_ok=True)
    manifest = {"expohm_revision": revision, "image_mirror": MIRROR, "mirror_revision": MIRROR_REV,
                "splits": {}, "expohm_files": {}}
    for name in ("train", "dev_unseen", "dev_seen"):
        source = gt / "fine_grained_hateful_memes" / f"{name}.json"
        dest = canonical / f"fine_{name}.jsonl"
        shutil.copyfile(source, dest)
        manifest["expohm_files"][dest.name] = sha256(dest)
    for kind in ("pc", "attack"):
        source = gt / "FB" / f"sharegpt_FB_train_{kind}_choice.json"
        dest = canonical / f"policy_{kind}.json"
        shutil.copyfile(source, dest)
        manifest["expohm_files"][dest.name] = sha256(dest)
    for split, size in SIZES.items():
        source = (canonical / "fine_dev_unseen.jsonl" if split == "dev_unseen"
                  else gt / "FB" / f"{split}.jsonl")
        original = {}
        for row in rows_from(source):
            key = image_id(row["id"])
            label = row.get("label")
            if split == "dev_unseen":
                label = {"hateful": 1, "not_hateful": 0}[row["gold_hate"][0]]
            if key in original or label not in (0, 1):
                raise ValueError(f"Invalid metadata in {split}/{key}")
            original[key] = {"id": key, "image": f"img/{key}.png", "label": label}
        if len(original) != size:
            raise ValueError(f"{split}: expected {size}, got {len(original)}")
        shards = sorted((root / "parquet").glob(f"{split}-*.parquet"))
        if len(shards) != (7 if split == "train" else 1):
            raise ValueError(f"Incomplete download for {split}")
        observed = {}
        mismatches = []
        def persist(job):
            key, payload = job
            digest = hashlib.sha256(payload).hexdigest()
            destination = images / f"{key}.png"
            if destination.exists():
                if sha256(destination) != digest:
                    raise ValueError(f"Conflicting image bytes for {key}")
            else:
                tmp = destination.with_suffix(".tmp")
                tmp.write_bytes(payload)
                with Image.open(tmp) as check:
                    check.verify()
                tmp.replace(destination)
            return key, digest

        with ThreadPoolExecutor(max_workers=24) as pool:
            for shard in shards:
                for batch in pq.ParquetFile(shard).iter_batches(batch_size=128):
                    jobs = {}
                    for row in batch.to_pylist():
                        key = image_id(row["id"])
                        if key in observed or key in jobs or key not in original:
                            raise ValueError(f"Unexpected mirror ID {split}/{key}")
                        image = row["image"]
                        if Path(image["path"]).stem != key:
                            raise ValueError(f"Unexpected image for {split}/{key}")
                        if row["label"] is not None and int(row["label"]) != original[key]["label"]:
                            mismatches.append(key)
                        if not image["bytes"]:
                            raise ValueError(f"Missing image bytes for {split}/{key}")
                        jobs[key] = image["bytes"]
                    observed.update(pool.map(persist, jobs.items()))
        def fetch_missing(key):
            for repo, rev in ((MIRROR, MIRROR_REV), (EXTRA_MIRROR, EXTRA_REV)):
                url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/img/{key}.png"
                response = requests.get(url, timeout=60)
                if response.status_code == 404:
                    continue
                response.raise_for_status()
                _, digest = persist((key, response.content))
                return key, digest, url
            raise ValueError(f"Missing original image for {split}/{key}")

        fallback = {}
        with ThreadPoolExecutor(max_workers=16) as pool:
            for key, digest, url in pool.map(fetch_missing, sorted(original.keys() - observed.keys())):
                observed[key] = digest
                fallback[key] = url
        output = root / f"{split}.json"
        write_json(output, list(original.values()))
        manifest["splits"][split] = {
            "size": size, "labels": Counter(row["label"] for row in original.values()),
            "source_sha256": sha256(source), "sha256": sha256(output),
            "mirror_label_mismatch_ids": sorted(mismatches), "fallback_image_urls": fallback,
            "parquet_sha256": {shard.name: sha256(shard) for shard in shards},
            "image_sha256": observed,
        }
        print(split, size, manifest["splits"][split]["labels"], "mirror label mismatches", len(mismatches),
              flush=True)
    write_json(root / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("expo", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.expo)
