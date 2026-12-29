"""Reproduce the article analyses from measurements in this archive."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
EXTRA = ROOT / "MBRS_posthoc_reproduction"


def require(condition, diagnostic):
    if not condition:
        raise ValueError(diagnostic)


def verify_files():
    checks = {}
    for row in (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected, name = row.split("  ", 1)
        source = (ROOT / name).resolve()
        require(source.is_relative_to(ROOT) and name not in checks, "Invalid path")
        with source.open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        require(actual == expected, "File mismatch: " + name)
        checks[name] = actual
    nested = json.loads((EXTRA / "manifest.json").read_bytes())["files"]
    for name, digest in nested.items():
        require(checks.get(EXTRA.name + "/" + name) == digest, "Inconsistent manifest: " + name)
    return len(checks)


def verify_alignment():
    """Restore queue order from aligned group slots before comparing measurements."""
    counts = {}
    for name in ("COCO", "OI"):
        with np.load(ROOT / "followup" / (name + ".npz")) as original, \
                np.load(EXTRA / "data" / (name + ".npz")) as aligned:
            order = aligned["tie"].argsort(axis=-1)
            for field in original.files:
                array = np.take_along_axis(aligned[field], order, axis=-1)
                require(np.array_equal(original[field], array), f"{name} mismatch in {field}")
            counts[name] = dict(fields=len(original.files), requests=order.size)
            require(len(original.files) == 6, "Missing follow-up field")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New results directory outside the package")
    parser.add_argument("--engine", choices=("portable", "cuda"), default="portable")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(ROOT):
        parser.error("Choose a new results directory outside the package.")
    result = dict(engine=args.engine, files_checked=verify_files(), alignment=verify_alignment(), steps=[])
    out.mkdir(parents=True)
    primary = out / "primary"
    steps = [
        ("reproduce.py", "--engine", args.engine, "--out", primary),
        ("reproduce_followup.py", "--out", out / "followup", "--plot"),
        ("reproduce_followup_power.py", "--out", out / "power"),
        ("reproduce_calibration_size.py", "--out", out / "calibration"),
        (EXTRA / "run.py", "--json", out / "posthoc.json"),
        (EXTRA / "verify_article.py", "--json", out / "article.json"),
        ("plot_results.py", "--evidence", primary, "--output", out / "figures"),
        ("conditional_results.py", "--package", ROOT, "--predictions", primary / "predictions.npz",
         "--output", out / "conditional"),
        ("check_path_inputs.py", primary, "--engine", "numpy" if args.engine == "portable" else "cuda"),
        ("audit_boundaries.py", primary),
        ("check_queue.py", primary),
        (ROOT / "evidence" / "recompute.py",),
    ]
    for i, (script, *params) in enumerate(steps, 1):
        path = ROOT / script
        name = path.relative_to(ROOT).as_posix()
        print(f"[{i}/{len(steps)}] {name}", flush=True)
        subprocess.run([sys.executable, "-I", "-B", "-u", "-X", "utf8", str(path), *map(str, params)],
                       cwd=path.parent, env={**os.environ, "MPLBACKEND": "Agg"}, check=True)
        result["steps"].append(name)
    for name in ("primary", "followup", "calibration"):
        report = json.loads((out / name / "report.json").read_bytes())
        require(report["status"] == "MATCH", f"{name} calculation failed")
    for name in ("posthoc", "article"):
        report = json.loads((out / (name + ".json")).read_bytes())
        require(report["status"] == "PASS", f"{name} verification failed")
    result["status"] = "PASS"
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("PASS: archive checks, analyses and independent calculations completed.")


if __name__ == "__main__":
    main()
