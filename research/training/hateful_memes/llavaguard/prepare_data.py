"""Only the utilities called by the EVADE data builder."""
import hashlib, json, random
from collections import defaultdict
SEED = 42

def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)

def stratified(rows, n):
    if n == 0:
        return []
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["label"], row["category"]].append(row)
    quotas = {k: len(bucket) * n / len(rows) for k, bucket in buckets.items()}
    counts = {k: int(value) for k, value in quotas.items()}
    remaining = n - sum(counts.values())
    for key in sorted(quotas, key=lambda k: (-(quotas[k] - counts[k]), k))[:remaining]:
        counts[key] += 1
    rng = random.Random(SEED)
    chosen = [r for key in sorted(buckets) for r in
              rng.sample(sorted(buckets[key], key=lambda r: r["id"]), counts[key])]
    assert len(chosen) == n
    return chosen
