"""Check saved numerical evidence. This does not reconstruct the underlying fields."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines() if row]


def check(condition, label):
    if not condition:
        raise ValueError(label)


for manifest in ROOT.rglob("*.sha256"):
    for row in manifest.read_text().splitlines():
        digest, name = row.split(None, 1)
        path = manifest.parent / name.strip()
        check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, path)
print("Frozen source hashes match")

results = OUT / "FracL1/results"
rows = [item for f in sorted(results.glob("checked*_192.jsonl")) for item in lines(f)]
check(len(rows) == 234 and len({r["sha"] for r in rows}) == 72, "audit coverage")
check(sum(r["total"] for r in rows) == 16992, "prefix count")
records = {}
for path in (results / "held").glob("*.json"):
    item = read(path)
    records[item["case"], item["mode"], item["rep"]] = item
check(len(records) == 39, "launch count")
for row in rows:
    key = row["i"], row["mode"], row["rep"]
    calls = records[key]["rows"]
    call, = [c for c in calls if c["j"] == row["j"] and c["s"] == row["s"]]
    check(row["sha"] == call["sha"] and row["bound"] == call["bound"], key)
    check(len(row["high"]) == row["passed"] == row["total"], key)
    check(all(0 <= e <= row["bound"] <= 1e-6 for e in row["high"]), key)
print("72 fields, 234 applications, 16,992 prefix comparisons")
print("Maximum audit upper endpoint", max(max(r["high"]) for r in rows))
failed = {k for k,v in records.items() if v["status"] != "ok"}
check(failed == {(2, "diagonal", i) for i in range(3)}, "failure scope")
check(all("degree cap" in records[k]["reason"] for k in failed), "failure reason")
print("Three diagonal metric refusals at grading 14")
for i in range(3):
    plans = {}
    for mode in ("local", "cached", "stream"):
        runs = [r for (idx,m,_),r in records.items() if i == idx and m == mode]
        if not runs:
            continue
        check(len(runs) == 3, mode)
        l = []
        for run in runs:
            common = [r for r in run["rows"] if r["j"] == 0]
            check(len(common) == 3, mode)
            l.append((run["setup"], mean(t[0] for r in common for t in r["times"])))
        a, b = map(median, zip(*l))
        plans[mode] = lambda n, setup=a, query=b: setup + n*query
        print("Case", i, mode, "setup/query CPU ms", round(a*1000, 3), round(b*1000, 3))
    first = next(n for n in range(1, 1000)
                 if plans["local"](n) < min(fn(n) for m,fn in plans.items() if m != "local"))
    check(first == [5,1,1][i], i)
    print("First strict win over available direct methods", first)
