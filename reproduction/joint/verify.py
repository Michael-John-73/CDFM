"""Check each post hoc queue against its measured scores and export Tables 3, S12 and S13."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
from scipy.stats import sem, t

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "posthoc"
METHODS = ("D", "U", "DU", "J")
LAYOUTS = ("path", "mixed", "pooled")


def read_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def compare_rows(actual, expected):
    rows = read_rows(actual)
    target = read_rows(expected)
    if len(rows) != len(target):
        raise ValueError(f"Wrong row count in {actual}")
    for a, b in zip(rows, target, strict=True):
        if a.keys() != b.keys():
            raise ValueError(f"Wrong columns in {actual}")
        for k, value in b.items():
            if k in ("source", "layout", "policy", "comparator"):
                if a[k] != value:
                    raise ValueError(f"Different {k} in {actual}")
            else:
                np.testing.assert_allclose(float(a[k]), float(value), atol=1e-8, rtol=0)
    return rows


def export(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_priorities():
    priorities = {"COCO": np.empty((160, 2000), int), "OI": np.empty((40, 2000), int)}
    paths = json.loads((DATA / "design.json").read_bytes())["paths"]
    with (HERE / "Supplementary_Data_1.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == "fit":
                continue
            pos = 100 * paths.index(row["path"]) + int(row["position"])
            priorities[row["split"]][int(row["block"]), pos] = int(row["priority"])
    return priorities


def verify(results):
    base = results / "joint"
    output = results / "manuscript"
    output.mkdir(exist_ok=True)
    summary = compare_rows(base / "summary.csv", HERE / "expected_summary.csv")
    differences = compare_rows(base / "paired.csv", HERE / "expected_paired.csv")
    point = {(r["source"], r["layout"], r["policy"]): r for r in summary}
    vs = {(r["source"], r["layout"], r["comparator"]): r for r in differences}
    if len(point) != 24 or len(vs) != 18:
        raise ValueError("Incomplete post hoc panel")
    priorities = load_priorities()
    table3, zeros = [], {}
    sets = 0
    for source_index, (source, blocks) in enumerate((("COCO", 160), ("OI", 40))):
        def array(key):
            return np.load(DATA / f"{source}__{key}.npy", allow_pickle=False).reshape(blocks, 2000)
        d = array("changes").astype(int)
        y = array("final_errors") > 0
        f = array("pre_errors") > 0
        u = array("u")
        j = np.load(base / f"{source}_joint_score.npy", allow_pickle=False)
        priority = priorities[source]
        if not np.all(np.sort(priority, axis=1) == np.arange(2000)):
            raise ValueError("Invalid cross-path priority order")
        if np.any(y & ~f & (d != 0)):
            raise ValueError("The recorded zero-change property no longer holds")
        for layout in LAYOUTS:
            size, quota = (2000, 200) if layout == "pooled" else (100, 10)
            repeats = 100 if layout == "mixed" else 1
            saved = np.load(base / f"{source}_{layout}_selections.npy", mmap_mode="r")
            if saved.shape != (repeats, 4, blocks, 200):
                raise ValueError("Wrong selection array shape")
            totals = np.zeros((repeats, 4, blocks, 3), dtype=np.int32)
            zero = 0
            for r in range(repeats):
                idx = np.tile(np.arange(2000), (blocks, 1))
                if layout == "mixed":
                    rng = np.random.default_rng([20261230, source_index, r])
                    pairs = np.tile(np.arange(1000), (blocks, 1))
                    for row in pairs:
                        rng.shuffle(row)
                    idx[:, 0::2] = pairs * 2
                    idx[:, 1::2] = pairs * 2 + 1

                def queue(a):
                    return np.take_along_axis(a, idx, axis=1).reshape(-1, size)
                c, score, tie, joint = map(queue, (d, u, priority, j))
                zero += int(np.count_nonzero((c > 0).sum(axis=1) < quota))
                # Sort locally to cross-check the rank/partition implementation.
                keys = [(tie, -c), (tie, -score), (tie, -score, -c), (tie, -joint)]
                for m, key in enumerate(keys):
                    local = np.lexsort(key, axis=1)[:, :quota]
                    chosen = np.take_along_axis(idx.reshape(-1, size), local, axis=1).reshape(blocks, 200)
                    np.testing.assert_array_equal(np.sort(chosen), np.sort(saved[r, m]))
                    hit = np.take_along_axis(y, chosen, axis=1)
                    persistent = hit & np.take_along_axis(f, chosen, axis=1)
                    totals[r, m] = np.column_stack([a.sum(1) for a in (hit, hit & ~persistent, persistent)])
                    sets += len(local)
            zeros[f"{source}_{layout}"] = zero
            avg = totals.mean(axis=0)
            for m, method in enumerate(METHODS):
                recorded = point[source, layout, method]
                observed = avg[m].sum(axis=0)
                np.testing.assert_allclose(observed, [float(recorded[k]) for k in
                                           ("detections", "new", "persistent")], rtol=0, atol=1e-7)
                np.testing.assert_allclose(avg[m, :, 0].mean()/2, float(recorded["precision"]), atol=1e-9)
                if method == "DU":
                    continue
                paired = (avg[2, :, 0] - avg[m, :, 0]) / 2
                interval = t.interval(.95, blocks-1, loc=paired.mean(), scale=sem(paired))
                row = vs[source, layout, method]
                np.testing.assert_allclose([paired.mean(), *interval], [float(row[k]) for k in
                                           ("du_minus_pp", "lower", "upper")], rtol=0, atol=1e-9)
            contrast = vs[source, layout, "J"]
            table3.append(dict(layout=layout, source=source, **{
                name + "_pct": point[source, layout, name]["precision"] for name in ("D", "U", "J", "DU")
            }, DU_minus_J_pp=contrast["du_minus_pp"], lower=contrast["lower"], upper=contrast["upper"]))
    if sets != 1616800 or [zeros[s + "_" + q] for s in ("COCO","OI") for q in LAYOUTS] != [960,80,0,240,4,0]:
        raise ValueError("Queue audit mismatch")
    table3.sort(key=lambda r: (LAYOUTS.index(r["layout"]), r["source"]))
    export(output / "table3.csv", table3)
    export(output / "table_S12.csv", summary)
    export(output / "table_S13.csv", differences)
    details = dict(status="PASS", scope="Post hoc comparisons with original per-path controls",
                   matched_policy_queues=sets, zero_count_cutoffs=zeros, intervals=18, policy_rows=24)
    (base / "verification.json").write_text(json.dumps(details, indent=2)+"\n", encoding="utf-8")
    print(f"Verified {sets:,} policy selections. Exported Tables 3, S12 and S13.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))

