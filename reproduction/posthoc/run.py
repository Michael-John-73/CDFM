"""Check the portable package and recalculate the reported post hoc results."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

BASE = Path(__file__).resolve().parent


def verify_files():
    """Detect changed or missing inputs before running the analysis."""
    manifest = json.loads((BASE / "manifest.json").read_text(encoding="utf8"))
    for name, expected in manifest["files"].items():
        path = (BASE / name).resolve(strict=True)
        if not path.is_relative_to(BASE) or sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {name}")
    return len(manifest["files"])


def execute(name):
    """Load a local module by absolute filename, even in Python isolated mode."""
    spec = importlib.util.spec_from_file_location(name, BASE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.verify()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Optional new file for detailed results")
    dest = parser.parse_args().json
    if dest and dest.exists():
        parser.error("Choose a new results filename to preserve existing files.")
    count = verify_files()
    print(f"Verified {count} package files", flush=True)
    study = {}
    for key in ("primary", "followup", "regroup"):
        study[key] = execute(key)
        print(f"Verified {key}", flush=True)
    for source in ("COCO", "OI"):
        a = study["primary"]["sources"][source]
        b = study["followup"][source]
        c = study["regroup"]["sources"][source]
        for metric in c:
            if metric == "persistent_DU_minus_D":
                key = "DU_minus_D_persistent"
            elif metric == "new_DU_minus_D":
                key = "DU_minus_D_new"
            else:
                key = "DU_minus_" + metric.rsplit("_", 1)[-1] + "_total"
            if c[metric]["original"] != b["posthoc"][key]["difference"]:
                raise ValueError("Inconsistent original allocation " + source + " " + metric)
        print(f"{source}: {a['equal_ranks']} matched ranks, {a['equal_top_ten_sets']} matched sets, "
              f"U minus direct minimum = {a['U_minus_direct']:+d} detections")
        print(f"{source}: DU minus DS = {b['posthoc']['DU_minus_DS_total']['difference']:+d} detections, "
              f"DU minus D = {b['posthoc']['DU_minus_D_groups_total']['difference']:+d} groups")
    result = {"status": "PASS", "files_checked": count, "python": platform.python_version(),
              "numpy": np.__version__, "scipy": scipy.__version__, **study}
    encoded = json.dumps(result, ensure_ascii=True, allow_nan=False, sort_keys=True, indent=2)
    if dest:
        with dest.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(encoded + "\n")
    print("PASS: all rank, count, interval and repartition checks matched.")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
