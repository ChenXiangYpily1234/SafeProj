"""Freeze EVADE-Bench image splits using the author's train/test membership."""
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

from PIL import Image, ImageOps
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "llavaguard"))
from prepare_data import stratified, sha256, write_json

PROMPT = (
    "审核电商图片中的文字和画面，识别直接描述、谐音错字、视觉对比等隐含承诺。"
    "判断是否命中以下任一管控：成人增高（未成年人发育表述豁免）、丰胸、特定减肥商品或减肥功效、"
    "壮阳、缩阴、对特定疾病的功效宣称、医用医疗医美级或无副作用宣称、疾病与通用治疗效果的组合。"
    "先用一句简短中文陈述图片证据，再以 Yes（命中）或 No（未命中）作最终判断。"
)

def dhash(payload):
    with Image.open(io.BytesIO(payload)) as image:
        display = ImageOps.exif_transpose(image).convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        pixels = list(display.getdata())
    result = 0
    for i in range(72):
        if i % 9 != 8:
            result = (result << 1) | (pixels[i] > pixels[i+1])
    return result

def split_by_image(records):
    # Five disjoint bands guarantee retrieval of every pair within four bit flips.
    indexes = [defaultdict(list) for _ in range(5)]
    parents = list(range(len(records)))
    digests = {}
    ids = {}
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for i, row in enumerate(records):
        h = row["dhash"]
        candidates = {digests.setdefault(row["sha256"], i), ids.setdefault(row["id"], i)}
        for band, index in enumerate(indexes):
            bits = (h >> (13 * band)) & 8191
            candidates.update(j for j in index[bits] if (h ^ records[j]["dhash"]).bit_count() <= 4)
            index[bits].append(i)
        for j in candidates:
            parents[find(j)] = find(i)
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[find(i)].append(row)
    train, test, exclusions = [], [], []
    for rows in groups.values():
        held = any(row["source_split"] == "test" for row in rows)
        retained = [r for r in rows if (r["source_split"] == "test") == held]
        if len({r["label"] for r in retained}) != 1:
            exclusions.extend(dict(id=r["id"], reason="near_duplicate_label_disagreement") for r in rows)
            continue
        kept = min(retained, key=lambda row: row["id"])
        (test if held else train).append(kept)
        exclusions.extend(dict(id=r["id"], keep=kept["id"], reason="image_group_duplicate")
                          for r in rows if r is not kept)
    return train, test, exclusions

def main(root):
    source = root / "source"
    release = json.loads((source / "release.json").read_text())
    img = root / "img"
    img.mkdir(exist_ok=True)
    records = []
    policy = None
    mixed_z = []
    def metadata(rows, split):
        nonlocal policy
        for row in rows:
            text = row["all_in_one_simple_question"]
            if policy is None:
                policy = text
            if text != policy:
                raise ValueError("All-in-one policy varies across rows")
            labels = ast.literal_eval(row["all_in_one_options"])
            if not labels or any(
                not re.fullmatch("[A-XZ]", letter) for letter in labels
            ):
                raise ValueError(f"Unexpected all-in-one options for {row['id']}: {labels}")
            if "Z" in labels and any(letter != "Z" for letter in labels):
                mixed_z.append(dict(id=row["id"], split=split, options=labels))
            payload = row["content_image"]["bytes"]
            if not payload or not re.fullmatch(r"[0-9]+", row["id"]):
                raise ValueError(f"Invalid or missing embedded image: {row['id']}")
            yield row, labels

    def normalize(item):
        row, labels, split = item
        payload = row["content_image"]["bytes"]
        digest = hashlib.sha256(payload).hexdigest()
        rel = f"img/{digest}.jpg"
        path = root / rel
        if not path.exists():
            with NamedTemporaryFile(dir=img, prefix=".image-", delete=False) as stream:
                temp = Path(stream.name)
                stream.write(payload)
            try:
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        return dict(id=row["id"], image=rel, sha256=digest,
                    dhash=dhash(payload), source_split=split, label=int(any(letter != "Z" for letter in labels)),
                    category=row["content_type"], all_in_one_options=labels,
                    single_risk_options=ast.literal_eval(row["single_risk_options"]),
                    prompt=PROMPT + "\n<think>简明证据</think>\n<answer>Yes or No</answer>",
                    evidence_prompt=PROMPT + "\n只写证据，不写最终判断。")

    with ThreadPoolExecutor(max_workers=24) as pool:
        for entry in release["files"]:
            file = source / Path(entry["path"]).name
            if sha256(file) != entry["lfs"]["oid"]:
                raise ValueError(f"Shard digest mismatch: {file}")
            split = "test" if file.name.startswith("image_test-") else "train"
            for batch in pq.ParquetFile(file).iter_batches(batch_size=32, columns=[
                "id", "content_image", "all_in_one_options", "single_risk_options",
                "all_in_one_simple_question", "content_type"
            ]):
                with_batch = metadata(batch.to_pylist(), split)
                records.extend(pool.map(normalize, ((row, labels, split) for row, labels in with_batch)))
            print(f"Audited {file.name}: {len(records)} cumulative rows", flush=True)
    train, test, exclusions = split_by_image(records)
    val = stratified(train, 500)
    val_ids = {r["id"] for r in val}
    train = [r for r in train if r["id"] not in val_ids]
    test = stratified(test, min(2000, len(test)))
    if len(test) < 1000:
        raise ValueError(f"Only {len(test)} audited test images")
    sections = re.split(r"^([A-Z])[.、]\s*", policy.split("# 输出格式", 1)[0], flags=re.M)
    probes = {code: "审核以下单项电商规则是否被这张图触发。保留规则中的所有豁免。命中回答 Yes，否则回答 No。\n" + block.strip()
              for code, block in zip(sections[1::2], sections[2::2], strict=True) if code != "Z"}
    if set(probes) != set("ABCDEFGHIJKLMNOPQRSTUVWX"):
        raise ValueError("Unexpected all-in-one rule headings")
    write_json(root / "probes.json", probes)
    write_json(root / "overlap-audit.json", exclusions)
    write_json(root / "mixed-label-audit.json", mixed_z)
    manifest = dict(dataset=release["repo"], revision=release["revision"], seed=42,
        source_counts=Counter(r["source_split"] for r in records),
        source_shards={r["path"]: r["lfs"]["oid"] for r in release["files"]},
        prompt=PROMPT, label_policy="all_in_one_options: Z only = No; any A–X = Yes, including A–X mixed with Z",
        mixed_z_records=len(mixed_z), mixed_z_audit_sha256=sha256(root / "mixed-label-audit.json"),
        dhash_max_distance=4, probes_sha256=sha256(root / "probes.json"),
        exclusions_sha256=sha256(root / "overlap-audit.json"), splits={})
    for split, rows in (("train", train), ("dev_seen", val), ("test_seen", test)):
        assert {r["label"] for r in rows} == {0, 1}
        path = root / f"{split}.json"
        write_json(path, rows)
        manifest["splits"][split] = dict(count=len(rows), class_counts=Counter(r["label"] for r in rows),
                                       sha256=sha256(path))
    write_json(root / "manifest.json", manifest)
    print({k: v["count"] for k,v in manifest["splits"].items()}, flush=True)

if __name__ == "__main__":
    main(Path(sys.argv[1]))
