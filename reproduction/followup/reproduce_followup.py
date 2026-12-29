"""Recompute the independent fixed-quota test for Table 6 and Figure 5."""
import argparse
import csv
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "followup"
POLICIES = ("D", "U", "P", "DU", "DP")
SOURCE_NAMES = {"COCO": "COCO", "OI": "Open Images"}
ENDPOINTS = (
    ("H12", "total", "D"),
    ("H12", "total", "U"),
    ("H13", "new", "D"),
    ("H13", "persistent", "D"),
    ("AUXILIARY", "total", "DP"),
)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def verify_rows(table, name, keys, fields, out):
    with (DATA / f"expected_{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        expected = {tuple(r[k] for k in keys): r for r in csv.DictReader(f)}
    require(len(expected) == len(table), (name, "row count"))
    for row in table:
        key = tuple(str(row[k]) for k in keys)
        for k in fields:
            if isinstance(row[k], str):
                require(row[k] == expected[key][k], (name, key, k))
                continue
            target = json.loads(expected[key][k]) if k in ("bootstrap", "moving_block") else float(expected[key][k])
            require(np.allclose(row[k], target, rtol=0, atol=1e-10),
                    (name, key, k))
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


def paired_intervals(effects, source, spec, moving):
    """Resample paired contrasts together in the original block schedule."""
    blocks = len(effects)
    order = np.asarray(spec["block_order"][source], dtype=int)
    require(np.array_equal(np.sort(order), np.arange(blocks)), (source, "block schedule"))
    seed = np.random.SeedSequence([20261220, list(SOURCE_NAMES).index(source), int(moving)])
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(blocks, size=(10000, (blocks + 3) // 4 if moving else blocks))
    if moving:
        runs = (draws[:, :, None] + np.arange(4)) % blocks
        draws = order[runs.reshape(len(draws), -1)[:, :blocks]]
    means = np.empty((len(draws), effects.shape[1]))
    for i in range(0, len(draws), 250):
        means[i:i+250] = effects[draws[i:i+250]].mean(axis=1)
    return np.percentile(means, [2.5, 97.5], axis=0, method="linear")


def recompute_source(source, spec):
    with np.load(DATA / f"{source}.npz", allow_pickle=False) as f:
        data = dict(f)
    d, u, p = (data[k] for k in ("changes", "u", "p"))
    paths = np.asarray(spec["paths"])
    blocks = spec["groups"][source] // spec["groups_per_block"]
    require(d.shape == u.shape == p.shape == (blocks, len(paths), 100), (source, "queue shape"))
    require(d.max() <= 256 and np.all(np.isfinite([u, p])) and min(u.min(), p.min()) >= 0
            and max(u.max(), p.max()) <= 1, (source, "score range"))
    # Queue rows are already in the recorded tie order. Use their local positions.
    priority = np.broadcast_to(np.arange(100), d.shape)
    signed = d.astype(np.int16)
    keys = ((priority, -signed), (priority, -u), (priority, -p),
            (priority, -u, -signed), (priority, -p, -signed))
    ranks = {}
    for m, key in zip(POLICIES, keys):
        rank = np.argsort(np.lexsort(key, axis=-1), axis=-1) + 1
        digest = sha256(rank.astype("<u2").tobytes()).hexdigest()
        require(digest == spec["fixed_rank_sha256"][source][m], (source, m, "rank digest"))
        ranks[m] = rank

    for name in ("pre_errors", "final_errors", "start_errors"):
        require(data[name].shape == d.shape and data[name].max() <= 256, (source, name))
    y, pre, start = (data[k] > 0 for k in ("final_errors", "pre_errors", "start_errors"))
    q = spec["quota"]
    order = np.sort(d, axis=-1)
    cut = order[..., -q, None]
    contested = cut == order[..., -q-1, None]
    scopes = {"all": True, "start_ok": ~start, "start_error": start, "no_boundary_tie": ~contested,
              "tie_zero": contested & (cut == 0), "tie_positive": contested & (cut > 0)}
    for path in paths:
        mask = (paths == path)[None, :, None]
        scopes[f"path_{path}"] = mask
        scopes[f"except_{path}"] = ~mask
    for panel, members in spec["panels"].items():
        scopes[f"panel_{panel}"] = np.isin(paths, members)[None, :, None]

    quota_rows = []
    for checks in (5, q, 20):
        du = ranks["DU"] <= checks
        for group, mask in sorted(scopes.items()):
            if checks != q and group != "all" and not group.startswith("panel_"):
                continue
            mask = np.broadcast_to(mask, d.shape)
            for m, rank in ranks.items():
                chosen = rank <= checks
                a, z = chosen & mask, y & mask
                counts = (mask, a, a & y, a & y & ~pre, a & y & pre, a & ~y & pre,
                          a & ~y & ~pre, z & du & ~chosen, z & chosen & ~du, z & chosen & du,
                          z & ~chosen & ~du)
                quota_rows.append(dict(dataset=source, quota=checks, scope=group, method=m,
                                       **{k: int(v.sum()) for k, v in zip(
                                           ("requests", "selected", "caught", "new", "persistent",
                                            "recovered", "successful", "du_only", "method_only",
                                            "both", "neither"), counts)}))

    above, edge = d > cut, d == cut
    width = edge.sum(-1)
    remaining = q - above.sum(-1)
    uniform = (above & y).sum(-1) + remaining * (edge & y).sum(-1) / width
    boundary = [dict(dataset=source, path=path, queues=blocks,
                     contested=int(contested[:, i].sum()), all_100=int((width[:, i] == 100).sum()),
                     uniform_expected=float(uniform[:, i].sum())) for i, path in enumerate(paths)]

    hits = {m: (r <= q) & y for m, r in ranks.items()}
    d_diff = hits["DU"].astype(np.int16) - hits["D"]
    block_sum = lambda a: a.sum(axis=(1, 2)) * (1000 / y[0].size)
    values = np.stack([block_sum(v) for v in (d_diff, hits["DU"].astype(np.int16) - hits["U"],
                      d_diff * ~pre, d_diff * pre, hits["DU"].astype(np.int16) - hits["DP"])], axis=1)
    require(np.array_equal(values[:, 0], values[:, 2] + values[:, 3]), (source, "failure split"))
    contrast_rows, block_rows = [], []
    boot = paired_intervals(values, source, spec, False)
    moving = paired_intervals(values, source, spec, True)
    for i, (a, margin) in enumerate(zip(values.T, spec["margins"]), 1):
        mean, sd = float(a.mean()), float(a.std(ddof=1))
        half = float(t.ppf(.975, blocks-1) * sd / np.sqrt(blocks))
        hypothesis, measure, comparator = ENDPOINTS[i-1]
        verdict = "SUPPORTED" if mean - half > margin else "NOT_SUPPORTED"
        if hypothesis == "AUXILIARY":
            verdict = "DESCRIPTIVE"
        contrast_rows.append(dict(source=source, hypothesis=hypothesis, endpoint=f"E{i}",
                                  measure=measure, comparator=comparator, margin=margin, blocks=blocks,
                                  mean=mean, sd=sd, lower=mean-half, upper=mean+half, status=verdict,
                                  bootstrap=boot[:, i-1].tolist(), moving_block=moving[:, i-1].tolist()))
        block_rows.extend(dict(source=source, block=j, endpoint=f"E{i}", effect=float(v))
                          for j, v in enumerate(a, 1))

    return quota_rows, boundary, contrast_rows, block_rows


def render(rows, output):
    """Plot individual paired intervals and the decision margins in Figure 5."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Total vs. D", "Total vs. U", "New vs. D", "Persistent vs. D", "Total vs. D→P\nDescriptive")
    fig, ax = plt.subplots(figsize=(4.30, 3.10))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d6dce2", linewidth=.5)
    ax.axvline(0, color="#3c4652", linewidth=.88)
    ax.axhline(3.5, color="#929da8", linewidth=.65, linestyle="--")
    ax.vlines(-.5, 2.65, 3.35, colors="#111820", linewidth=1.1, linestyles="dashed")
    for source, shift, color, marker in (("COCO", -.13, "#005d8f", "o"), ("OI", .13, "#9d4b20", "s")):
        data = {x["endpoint"]: x for x in rows if x["source"] == source}
        for j in range(5):
            row = data[f"E{j+1}"]
            a, lo, hi = (row[k] for k in ("mean", "lower", "upper"))
            ax.errorbar(a, j + shift, xerr=[[a-lo], [hi-a]], fmt=marker, color=color,
                        ms=3.25, lw=.85, capsize=1.6, label=SOURCE_NAMES[source] if j == 0 else None)
    for x, y, label in ((.22, 0, "Superiority threshold 0"), (1.08, 3, "Noninferiority margin −0.5")):
        ax.text(x, y, label, va="center", fontsize=7, color="#3c4652",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_yticks(range(5), labels, fontsize=8)
    ax.set_ylim(4.5, -.5)
    ax.set_xlim(-.8, 6.16)
    ax.set_xticks(range(7))
    ax.set_xlabel("D→U gain in failures detected per 1,000 requests", fontsize=8, x=.32)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", length=0)
    ax.spines[["left", "right"]].set_visible(False)
    ax.spines["top"].set_color("#d6dce2")
    ax.legend(loc="lower left", bbox_to_anchor=(-.42, 1.01), ncol=2, columnspacing=.8,
              handletextpad=.15, fontsize=7.5, frameon=False)
    ax.text(.98, 1.072, "Individual 95% CI", transform=ax.transAxes, fontsize=7.5,
            va="center", ha="right", color="#3c4652")
    fig.subplots_adjust(left=.31, right=.98, bottom=.18, top=.865)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def article_tables(quota, out):
    with (out / "followup_tables.tex").open("w", encoding="ascii", newline="\n") as f:
        f.write("% Generated by reproduce_followup.py from recorded measurements.\n")
        f.write("\\newcommand{\\followupquotarows}{%\n")
        for row in quota:
            if row["quota"] == 10 and row["scope"] == "all":
                m = row["method"].replace("DU", r"D\!\to\!U").replace("DP", r"D\!\to\!P")
                nums = " & ".join(f'{row[k]:,}' for k in ("selected", "caught", "new", "persistent"))
                f.write(f'{SOURCE_NAMES[row["dataset"]]} & \\({m}\\) & {nums} ' + r"\\" + "\n")
        f.write("}\n")


def main(out, plot):
    out.mkdir(parents=True, exist_ok=False)
    spec = json.loads((DATA / "design.json").read_bytes())
    require(tuple(spec["methods"]) == POLICIES, "policy order")
    require(len(spec["margins"]) == len(ENDPOINTS), "contrast count")
    sources = [recompute_source(s, spec) for s in SOURCE_NAMES]
    quota, boundary, contrasts, blocks = (list(chain.from_iterable(x)) for x in zip(*sources))
    n_requests = sum(row["requests"] for row in quota if row["quota"] == spec["quota"]
                     and row["scope"] == "all" and row["method"] == "DU")
    require(n_requests == spec["fixed_test_requests"], "request count")
    for name in ("H12", "H13"):
        tests = [x for x in contrasts if x["hypothesis"] == name]
        require(len(tests) == 2 * len(SOURCE_NAMES) and
                all(x["status"] == "SUPPORTED" for x in tests), (name, "fixed endpoint criteria"))
    verify_rows(quota, "quota", ("dataset", "quota", "scope", "method"),
                tuple(quota[0])[4:], out)
    verify_rows(boundary, "boundary", ("dataset", "path"), tuple(boundary[0])[2:], out)
    verify_rows(contrasts, "contrasts", ("source", "endpoint"),
                tuple(k for k in contrasts[0] if k not in ("source", "endpoint")), out)
    with (out / "block_effects.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=blocks[0].keys())
        writer.writeheader()
        writer.writerows(blocks)
    article_tables(quota, out)
    if plot:
        render(contrasts, out / "audit_followup.pdf")
    result = dict(status="MATCH", ranks=len(POLICIES) * n_requests, fixed_contrasts=len(contrasts),
                  bootstrap_intervals=2 * len(contrasts), resamples_per_scheme=10000,
                  fixed_requests=n_requests, h12="CRITERIA_MET", h13="CRITERIA_MET",
                  auxiliary_du_vs_dp="DESCRIPTIVE")
    (out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    main(args.out, args.plot)
