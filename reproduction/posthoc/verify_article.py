"""Verify the independent audit in Table 6, Sections V-E to VII and Appendix C.

Run next to followup.py. All calculations use recorded anonymous requests.
No model fitting, resampling or new hypothesis tests occur here. Run run.py
separately for the primary analysis and the 100 queue reassignments per source.

Dd0 is D followed by the smallest pre-final margin. Dd0, DS, coverage and
path-specific comparisons are post hoc. Intervals are individual two-sided
95% Student intervals across source blocks, without multiplicity adjustment.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
INPUT_HASHES = {
    "followup.py": "b76b6fd7f2a7469a0a0fc50ebd9d72579d51ca9275ed6991e608b175ed31c1e7",
    "data/design.json": "51bdc55f7f26baaecda72aea04a33ab112c439cfe77a3433949363b0b3f3271d",
    "data/heads.npz": "a32dd1d542fe0a005e9e6de4227950767bd08aaa9c93a6c286ad95d309c3d89c",
    "data/COCO.npz": "c2604db311918ea4ffa97f6e8623233d351f8d94d54b3af977b85efa75e918ab",
    "data/OI.npz": "d05dfbe23122243bc5dd8f801e2d339920738d2246a3aacb9b31206584c1488e",
    "expected/ds_rank_sha256.json": "6d429859ccea8d013e291103c0a0176540f6135522386009bb34f745e3fc2d7d",
}
# Separate post hoc Python tuple sort by (-changes, minimum margin, priority).
# Serialize one-based ranks in queue tie order as little-endian uint16.
DD0_HASH = {
    "COCO": "029d840258de7a2b1eccbfb04a1ad29ef0d480f8b9e3a8de3fd7707eb944186b",
    "OI": "f1af96918e6e2050107b78a287dc7e9c1fda08cb9d0864891ab3e454c0de27c9",
}
ZERO_PATHS = ["BA", "AC", "BAC", "AAB", "BAA", "BBC"]
# Table 6(a,c). Each tuple gives detections, new, persistent and distinct
# groups reached. Type counts for DS and Dd0 are additional record checks.
POLICIES = {
    "COCO": {
        "D":   (24033, 1369, 22664, 4201),
        "U":   (23702, 4580, 19122, 3238),
        "P":   (23421, 4117, 19304, 4252),
        "DU":  (25462, 2796, 22666, 3732),
        "DP":  (25072, 2443, 22629, 3919),
        "DS":  (24997, 2303, 22694, 3579),
        "Dd0": (25032, 2444, 22588, 3968),
    },
    "OI": {
        "D":   (6182, 370, 5812, 903),
        "U":   (6319, 1037, 5282, 659),
        "P":   (6241, 860, 5381, 853),
        "DU":  (6562, 752, 5810, 771),
        "DP":  (6437, 626, 5811, 819),
        "DS":  (6476, 659, 5817, 743),
        "Dd0": (6442, 637, 5805, 842),
    },
}
# Table 6(b). DU minus D in total, new and persistent detections.
QUOTAS = {
    "COCO": {5: (804, 803, 1), 10: (1429, 1427, 2), 20: (1868, 2088, -220)},
    "OI": {5: (191, 191, 0), 10: (380, 382, -2), 20: (542, 570, -28)},
}
# Printed mean and endpoints. Yield uses detections per 1,000 incoming
# requests. Precision and coverage use percentages, their differences pp.
INTERVALS = {
    "COCO": {
        "precision_pct": "79.57 79.02 80.12",
        "coverage_pct": "46.65 45.40 47.90",
        "yield_vs_D": "4.466 4.151 4.781",
        "yield_vs_U": "5.500 5.031 5.969",
        "persistent_vs_D": "0.006 -0.085 0.097",
        "yield_vs_DS": "1.453 1.194 1.712",
        "yield_vs_Dd0": "1.344 1.119 1.568",
        "coverage_vs_D_pp": "-5.86 -6.71 -5.01",
        "coverage_vs_DP_pp": "-2.34 -2.96 -1.71",
        "coverage_vs_Dd0_pp": "-2.95 -3.56 -2.34",
    },
    "OI": {
        "precision_pct": "82.03 80.93 83.12",
        "coverage_pct": "38.55 35.11 41.99",
        "yield_vs_D": "4.750 4.214 5.286",
        "yield_vs_U": "3.038 2.113 3.962",
        "persistent_vs_D": "-0.025 -0.178 0.128",
        "yield_vs_DS": "1.075 0.646 1.504",
        "yield_vs_Dd0": "1.500 1.078 1.922",
        "coverage_vs_D_pp": "-6.60 -8.20 -5.00",
        "coverage_vs_DP_pp": "-2.40 -3.50 -1.30",
        "coverage_vs_Dd0_pp": "-3.55 -4.54 -2.56",
    },
}
# Table 13. Columns are COCO and OI. A dash requires ten detections
# under BOTH policies in EVERY queue. Other zero means still have intervals.
PATHS = {
    "BA":    ("4.19 3.16 5.22",     "5.50 3.10 7.90"),
    "CB":    ("0.00 -0.46 0.46",    "-0.25 -1.60 1.10"),
    "AC":    ("18.69 15.41 21.96",  "17.50 11.49 23.51"),
    "ACB":   ("0.50 -0.10 1.10",    "0.00 -0.72 0.72"),
    "BAC":   ("32.06 29.39 34.73",  "33.00 28.02 37.98"),
    "CBA":   ("0.06 -0.06 0.19",    "0.00 -"),
    "ABCA":  ("-0.75 -1.44 -0.06",  "-0.25 -1.13 0.63"),
    "BCAB":  ("0.00 -0.63 0.63",    "-0.75 -1.60 0.10"),
    "ABCAB": ("-0.13 -0.68 0.43",   "0.00 -1.02 1.02"),
    "BCABC": ("0.88 -0.27 2.02",    "1.00 -0.74 2.74"),
    "AAB":   ("4.06 2.80 5.33",     "5.00 1.93 8.07"),
    "BAA":   ("1.50 0.86 2.14",     "3.25 1.28 5.22"),
    "BBC":   ("28.81 26.03 31.60",  "31.25 26.27 36.23"),
    "CBB":   ("0.00 -",             "0.00 -"),
    "CCA":   ("-0.19 -0.40 0.02",   "0.00 -"),
    "ACC":   ("-0.25 -0.49 -0.01",  "0.00 -"),
    "ACBA":  ("0.06 -0.06 0.19",    "0.00 -"),
    "BACB":  ("-0.25 -0.71 0.21",   "0.00 -"),
    "BACAB": ("-0.31 -0.79 0.16",   "-0.25 -0.76 0.26"),
    "ACBBC": ("0.38 -0.28 1.03",    "0.00 -1.02 1.02"),
}


def check(label: str, observed, expected) -> None:
    """Fail even if Python is run with assertions disabled."""
    if observed != expected:
        raise ValueError(f"{label}: got {observed!r}, expected {expected!r}")


def printed(value: float, digits: int = 2) -> str:
    """Use the paper's display rule, including half steps such as -0.125."""
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def displayed_interval(estimate: dict, digits: int) -> str:
    return " ".join(printed(estimate[k], digits) for k in ("mean", "lower", "upper"))


def load_followup():
    """Check the exact inputs and load the sibling module in isolated mode."""
    for name, digest in INPUT_HASHES.items():
        path = (ROOT / name).resolve(strict=True)
        check(f"Package location of {name}", path.is_relative_to(ROOT), True)
        check(f"SHA-256 of {name}", sha256(path.read_bytes()).hexdigest(), digest)
    spec = importlib.util.spec_from_file_location("followup", ROOT / "followup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reconstruct(source: str, design: dict, model: dict, ds_hash: str, followup) -> tuple:
    """Check the seven full rankings before accessing any outcome arrays."""
    ranks, hashes, d, u, order, _, boundary = followup.reconstruct(source, design["paths"], model)
    with np.load(ROOT / "data" / f"{source}.npz", allow_pickle=False) as data:
        tie, minimum = data["tie"], data["margin7"][..., 0]
    # lexsort takes the primary key last. Lower margins are selected first.
    ranks["Dd0"] = np.lexsort((tie, minimum, -d), axis=-1).argsort(-1) + 1
    ordered = np.take_along_axis(ranks["Dd0"], order, axis=-1)
    hashes["Dd0"] = sha256(ordered.astype("<u2").tobytes()).hexdigest()
    expected = {**design["fixed_rank_sha256"][source], "DS": ds_hash, "Dd0": DD0_HASH[source]}
    check(source + " policy labels", set(ranks), set(POLICIES[source]))
    for name, rank in ranks.items():
        check(f"{source} {name} rank digest", hashes[name], expected[name])
        check(f"{source} {name} quota", bool(np.all((rank <= 10).sum(-1) == 10)), True)
    rounded = {places: np.lexsort((tie, -np.round(u, places), -d), axis=-1).argsort(-1) < 10
               for places in (3, 6)}
    return ranks, hashes, d, u, order, boundary, rounded


def path_results(source: str, hits: dict, paired) -> dict:
    """Reproduce Table 13 and the leave-one-path-out count check."""
    column = 0 if source == "COCO" else 1
    d, du = hits["D"], hits["DU"]
    gain = du.sum(-1) - d.sum(-1)
    result = {}
    for j, (path, row) in enumerate(PATHS.items()):
        label = f"{source}/{path}"
        delta = gain[:, j] * 10  # 1,000 requests / 100 requests per queue
        ceiling = bool(np.all(d[:, j].sum(-1) == 10) and np.all(du[:, j].sum(-1) == 10))
        check(label + " zero variance", bool(np.ptp(delta) == 0), ceiling)
        if ceiling:
            estimate = {"mean": 0.0, "sd": 0.0, "lower": None, "upper": None}
            display = "0.00 -"
        else:
            estimate = paired(delta)
            display = displayed_interval(estimate, 2)
        check(label + " Table 13", display, row[column])
        remaining = int(gain.sum() - gain[:, j].sum())
        check(label + " positive gain when omitted", remaining > 0, True)
        result[path] = {
            "per_1000": estimate, "printed": display, "ceiling": ceiling,
            "unequal_blocks": int(np.count_nonzero(delta)),
            "D_only": int((d[:, j] & ~du[:, j]).sum()),
            "DU_only": int((du[:, j] & ~d[:, j]).sum()),
            "gain_without_path": remaining,
        }
    if source == "COCO":
        check("COCO ACC sparse blocks", result["ACC"]["unequal_blocks"], 4)
        check("COCO CBB exchanged requests", (result["CBB"]["D_only"], result["CBB"]["DU_only"]),
              (180, 180))
    return result


def decompose_groups(source: str, counts: dict) -> dict:
    """Separate within-group differences from detections in exclusive groups."""
    expected = {
        # Shared groups, DU only, comparator only, then signed request contributions.
        "COCO": {"D": (3434, 298, 767, 2056, 408, -1035),
                 "DP": (3543, 189, 376, 594, 264, -468),
                 "Dd0": (3563, 169, 405, 720, 234, -524)},
        "OI": {"D": (692, 79, 211, 539, 119, -278),
               "DP": (724, 47, 95, 162, 73, -110),
               "Dd0": (729, 42, 113, 193, 63, -136)},
    }
    output = {}
    x = counts["DU"]
    for other, reference in expected[source].items():
        z = counts[other]
        shared = (x > 0) & (z > 0)
        plus, minus = (x > 0) & (z == 0), (x == 0) & (z > 0)
        groups = (int(shared.sum()), int(plus.sum()), int(minus.sum()))
        terms = (int((x - z)[shared].sum()), int(x[plus].sum()), -int(z[minus].sum()))
        check(f"{source} DU vs {other} decomposition", groups + terms, reference)
        check(f"{source} DU vs {other} net detections", sum(terms), int(x.sum() - z.sum()))
        labels = ("shared", "DU_only", "comparator_only")
        output[other] = {
            "groups": dict(zip(labels, groups)), "request_contributions": dict(zip(labels, terms)),
            "net_groups": groups[1] - groups[2], "net_requests": sum(terms),
        }
    return output


def audit_table(source: str, ranks: dict, hits: dict, failed: np.ndarray,
                previous: np.ndarray, paired) -> dict:
    """Verify Table 6 and the associated rates and contrasts."""
    coco = source == "COCO"
    new, persistent = failed & ~previous, failed & previous
    events = {"total": failed, "new": new, "persistent": persistent}
    blocks = len(failed)
    checks = blocks * 200
    check(source + " checks", checks, 32000 if coco else 8000)
    check(source + " failures", int(failed.sum()), 119783 if coco else 32563)
    check(source + " new failures", int(new.sum()), 42762 if coco else 11122)
    # Each pair of adjacent slots belongs to one source group across all paths.
    group_counts = {k: h.sum(1).reshape(blocks, 50, 2).sum(-1) for k, h in hits.items()}
    coverage = {k: (c > 0).sum(-1) for k, c in group_counts.items()}
    positive = int(failed.reshape(blocks, 20, 50, 2).any((1, 3)).sum())
    check(source + " groups with any failure", positive, 7835 if coco else 1960)
    policies = {}
    for name, hit in hits.items():
        values = {key: int((hit & mask).sum()) for key, mask in events.items()}
        values["groups"] = int(coverage[name].sum())
        check(f"{source} {name} Table 6(a,c)", tuple(values.values()), POLICIES[source][name])
        values["mean_references"] = float((ranks[name] <= 10).any(1).sum(1).mean())
        policies[name] = values
    check(source + " references", [printed(policies[k]["mean_references"]) for k in ("D", "DU")],
          ["63.24", "40.15"] if coco else ["58.70", "34.85"])

    quotas = {}
    for quota, expected in QUOTAS[source].items():
        delta = (ranks["DU"] <= quota).astype(np.int32) - (ranks["D"] <= quota)
        counts = {key: int(delta[mask].sum()) for key, mask in events.items()}
        check(f"{source} quota {quota} Table 6(b)", tuple(counts.values()), expected)
        counts["persistent_per_1000"] = counts["persistent"] * 1000 / failed.size
        quotas[str(quota)] = counts
    check(source + " persistent at 20", printed(quotas["20"]["persistent_per_1000"], 4),
          "-0.6875" if coco else "-0.3500")

    du = hits["DU"]
    recall = float(100 * du.sum() / failed.sum())
    check(source + " recall", printed(recall), "21.26" if coco else "20.15")
    estimates = {
        "precision_pct": paired(du.sum((1, 2)) * (100 / 200)),
        "coverage_pct": paired(coverage["DU"] * (100 / 50)),
    }
    for other in ("D", "U", "DP", "DS", "Dd0"):
        delta = du.astype(np.int32) - hits[other]
        estimates["yield_vs_" + other] = paired(delta.sum((1, 2)) * (1000 / 2000))
        if other == "D":
            for key in ("new", "persistent"):
                estimates[key + "_vs_D"] = paired((delta * events[key]).sum((1, 2)) * (1000 / 2000))
        if other in ("D", "DP", "Dd0"):
            difference = coverage["DU"] - coverage[other]
            estimates[f"coverage_vs_{other}_pp"] = paired(difference * (100 / 50))
    for name, expected in INTERVALS[source].items():
        digits = 2 if name.endswith(("_pct", "_pp")) else 3
        check(f"{source} {name}", displayed_interval(estimates[name], digits), expected)
    check(source + " new lower bound", printed(estimates["new_vs_D"]["lower"], 3),
          "4.169" if coco else "4.272")
    gain_pp = quotas["10"]["total"] * 100 / checks
    check(source + " precision gain", printed(gain_pp), "4.47" if coco else "4.75")
    return {
        "requests": int(failed.size), "blocks": blocks, "checks": checks,
        "failures": int(failed.sum()), "new_failures": int(new.sum()), "groups": blocks * 50,
        "groups_with_failure": positive, "DU_recall_pct": recall, "DU_precision_gain_pp_vs_D": gain_pp,
        "policies": policies, "DU_minus_D_by_quota": quotas, "DU_intervals": estimates,
        "DU_group_decomposition": decompose_groups(source, group_counts),
    }


def cutoff_checks(source: str, d: np.ndarray, masks: dict, hits: dict, initial: np.ndarray,
                  previous: np.ndarray, failed: np.ndarray, rounded: dict) -> dict:
    """Trace new and persistent detections at zero and positive cutoffs."""
    coco = source == "COCO"
    new, persistent = failed & ~previous, failed & previous
    check(source + " all new failures at zero changes", int((new & (d != 0)).sum()), 0)
    cutoff = np.sort(d, axis=-1)
    contested = cutoff[..., -10] == cutoff[..., -11]
    zero = contested & (cutoff[..., -10] == 0)
    positive = contested & ~zero
    paths = [path for j, path in enumerate(PATHS) if zero[:, j].any()]
    check(source + " zero paths", paths, ZERO_PATHS)
    check(source + " tied queues", (int(contested.sum()), int(zero.sum())),
          (2808, 960) if coco else (610, 240))
    check(source + " queues without cutoff ties",
          bool(np.array_equal(masks["DU"][~contested], masks["D"][~contested])), True)
    zero_new = {"all": int(new[zero].sum())}
    zero_new.update({name: int((hits[name] & new)[zero].sum()) for name in ("D", "DU")})
    check(source + " zero tie new failures", tuple(zero_new.values()),
          (14525, 1369, 2796) if coco else (4119, 370, 752))
    delta = hits["DU"].astype(np.int32) - hits["D"]
    positive_gain = int(delta[positive].sum())
    check(source + " positive tie gain", positive_gain, 0 if coco else -2)

    # Both COCO exceptions share a starting payload.
    check(source + " starts constant across paths", bool(np.all(initial == initial[:, :1])), True)
    check(source + " erroneous starts", int((initial[:, 0] > 0).sum()), 1 if coco else 0)
    exceptions = previous & (d == 0)
    exception_paths = [path for j, path in enumerate(PATHS) if exceptions[:, j].any()]
    check(source + " exception paths", exception_paths, ["AC", "AAB"] if coco else [])
    check(source + " exceptional requests", int(exceptions.sum()), 2 if coco else 0)
    check(source + " persistent DU-only exceptions",
          bool(np.all((initial[exceptions] > 0) & (delta[exceptions] == 1))), True)
    net = {label: int(delta[persistent & subset].sum())
           for label, subset in (("zero", d == 0), ("positive", d > 0))}
    check(source + " persistent by change count", tuple(net.values()), (2, 0) if coco else (0, -2))
    a, b = hits["D"] & persistent, hits["DU"] & persistent
    overlap = {"shared": int((a & b).sum()), "D_only": int((a & ~b).sum()),
               "DU_only": int((b & ~a).sum())}
    check(source + " persistent overlap", tuple(overlap.values()),
          (20232, 2432, 2434) if coco else (5407, 405, 403))

    rounding = {}
    for places, selected in rounded.items():
        changed = int((selected != masks["DU"]).any(-1).sum())
        gain = int((selected & failed).sum() - hits["DU"].sum())
        expected = (126, -1) if coco else (25, 0)
        check(f"{source} U rounded to {places} places", (changed, gain),
              expected if places == 3 else (0, 0))
        rounding[str(places)] = {"changed_queues": changed, "change_in_detections": gain}
    return {
        "queues": int(zero.size), "contested": int(contested.sum()), "zero_ties": int(zero.sum()),
        "zero_paths": paths, "new_failures_at_zero_ties": zero_new,
        "positive_tie_gain": positive_gain, "exception_paths": exception_paths,
        "persistent_net_by_bit_change_count": net, "persistent_overlap": overlap,
        "rounding_U": rounding,
    }


def check_diagnostics(source: str, diagnostics: dict, boundary: dict) -> None:
    """Check the printed uniform, candidate, path and bias summaries."""
    coco = source == "COCO"
    wins = diagnostics["path_wins_ties_losses"]
    check(source + " DU vs D", wins["D"], [11, 3, 6] if coco else [7, 9, 4])
    check(source + " DU vs U", wins["U"], [18, 2, 0])
    gains = diagnostics["DU_minus_by_path"]["DP"]
    check(source + " DU vs DP on AC and remaining paths", (gains["AC"], sum(gains.values()) - gains["AC"]),
          (283, 107) if coco else (81, 44))
    bias = diagnostics["bias_pp"]
    check(source + " O' and L' bias", (printed(bias["OP"]), printed(bias["LP"])),
          ("9.33", "-16.93") if coco else ("8.74", "-17.23"))
    check(source + " scores", diagnostics["scores_needed"], boundary["scores_computed"])
    check(source + " boundary scoring", (diagnostics["scores_needed"], diagnostics["tied_100"],
          printed(100 * diagnostics["score_fraction"])),
          (110522, 475, "34.54") if coco else (25973, 96, "32.47"))
    mean = diagnostics["uniform_D_expected"]
    diagnostics["DU_minus_uniform"] = diagnostics["DU_detections"] - mean
    check(source + " uniform tie breaking",
          (printed(mean), printed(diagnostics["uniform_D_sd"]), printed(diagnostics["DU_minus_uniform"])),
          ("23990.01", "31.02", "1471.99") if coco else ("6169.95", "15.28", "392.05"))


def worked_examples(cases: dict, order: np.ndarray, d: np.ndarray, hits: dict) -> None:
    """Verify one-based positions in the original priority order of block one."""
    bac, bbc = cases["BAC"], cases["BBC"]
    j = list(PATHS).index("BAC")
    ix = order[0, j]
    bac["positive_changes"] = (np.flatnonzero(d[0, j, ix] > 0) + 1).tolist()
    check("BAC positive change positions", bac["positive_changes"], [61, 82])
    for name in ("D", "DU"):
        bac[name]["hit_positions"] = (np.flatnonzero(hits[name][0, j, ix]) + 1).tolist()
    check("BAC D checks", bac["D"]["checks"], [1, 2, 3, 4, 5, 6, 7, 8, 61, 82])
    check("BAC DU checks", bac["DU"]["checks"], [2, 19, 35, 39, 47, 56, 61, 69, 76, 82])
    check("BAC D failures", bac["D"]["hit_positions"], [8, 61, 82])
    check("BAC DU failures", bac["DU"]["hit_positions"], [35, 47, 56, 61, 69, 76, 82])
    check("BAC and BBC failures", [case[k]["caught"] for case in (bac, bbc) for k in ("D", "DU")],
          [3, 7, 8, 6])
    for position, expected in {"8": ("0.138364", 0, 1), "35": ("0.971077", 0, 14)}.items():
        score, pre, final = bac["examples"][position]
        check("BAC position " + position, (printed(score, 6), pre, final), expected)


def verify() -> dict:
    """Return unrounded estimates for each source after checking the printed values."""
    followup = load_followup()
    design = json.loads((ROOT / "data/design.json").read_text(encoding="utf8"))
    ds = json.loads((ROOT / "expected/ds_rank_sha256.json").read_text(encoding="utf8"))
    check("Path order", design["paths"], list(PATHS))
    with np.load(ROOT / "data/heads.npz", allow_pickle=False) as archive:
        model = dict(archive)
    results = {}
    for source in ("COCO", "OI"):
        ranks, hashes, d, u, order, boundary, rounded = reconstruct(source, design, model, ds[source], followup)
        masks = {name: rank <= 10 for name, rank in ranks.items()}
        with np.load(ROOT / "data" / f"{source}.npz", allow_pickle=False) as data:
            initial, pre, final = (data[key] for key in ("start_errors", "pre_errors", "final_errors"))
        for array in (initial, pre, final):
            check(source + " bit errors", array.shape == d.shape and bool(np.all((array >= 0) & (array <= 256))), True)
        failed, previous = final > 0, pre > 0
        hits = {name: selected & failed for name, selected in masks.items()}
        table = audit_table(source, ranks, hits, failed, previous, followup.paired)
        diagnostic = followup.diagnostics(source, design["paths"], design["panels"], d, u, order,
                                           masks, failed, pre, final)
        diagnostic["DU_detections"] = int(hits["DU"].sum())
        check_diagnostics(source, diagnostic, boundary)
        if source == "COCO":
            worked_examples(diagnostic["first_block_examples"], order, d, hits)
        results[source] = {
            "rank_sha256": hashes, "table_6": table,
            "table_13": path_results(source, hits, followup.paired),
            "cutoff": cutoff_checks(source, d, masks, hits, initial, previous, failed, rounded),
            "diagnostics": diagnostic,
        }
    above_zero = [path for path in PATHS if all(
        (result["table_13"][path]["per_1000"]["lower"] or 0) > 0 for result in results.values())]
    check("Intervals above zero in both sources", above_zero, ZERO_PATHS)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Optional new file for detailed results")
    dest = parser.parse_args().json
    if dest and dest.exists():
        parser.error("Choose a new filename to preserve existing results.")
    results = verify()
    for source, result in results.items():
        table = result["table_6"]
        print(f"{source}: Table 6(c), detections / groups reached")
        for name, values in table["policies"].items():
            print(f"  {name:4} {values['total']:5} / {values['groups']:4}")
        print(f"{source}: Table 13, DU minus D per 1,000 requests (mean, lower, upper)")
        for path, row in result["table_13"].items():
            print(f"  {path:5} {row['printed']}")
    if dest:
        encoded = json.dumps({"status": "PASS", "sources": results}, allow_nan=False, indent=2)
        with dest.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(encoded + "\n")
    print("PASS: all independent audit checks matched the article.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
