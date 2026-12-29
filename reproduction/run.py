"""Run the MBRS paper from plain NumPy arrays and archived CSV measurements."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def source(pair):
    name, expected = pair
    path = (HERE / name).resolve()
    if not path.is_relative_to(HERE) or digest(path) != expected:
        raise ValueError("Unexpected source file or checksum: " + name)
    return path

def combine(parts):
    """Restore the [source, block, path, request, bit] array in original order."""
    if len(parts) != 16:
        raise ValueError("Expected eight five-block slices per image source.")
    array = np.empty((2, 40, 20, 100, 256), dtype="<f8")
    for index, pair in enumerate(parts):
        src, group = divmod(index, 8)
        shard = np.load(source(pair), allow_pickle=False)
        if shard.shape != (1, 5, 20, 100, 256) or shard.dtype != array.dtype:
            raise ValueError("Unexpected array layout in " + pair[0])
        array[src:src+1, group*5:group*5+5] = shard
    buf = io.BytesIO()
    np.save(buf, array, allow_pickle=False)
    buf.seek(0)
    return buf

def rebuild(target, members):
    """Build transient NumPy input containers in the verified manifest order."""
    with zipfile.ZipFile(target, "w", allowZip64=True) as container:
        for name, parts in members:
            if Path(name).name != name or not name.endswith(".npy"):
                raise ValueError("Unexpected array name")
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            stream = source(parts[0]).open("rb") if len(parts) == 1 else combine(parts)
            with stream, container.open(info, "w", force_zip64=True) as writer:
                shutil.copyfileobj(stream, writer, length=16*1024*1024)

def prepare(base):
    layout = json.loads((HERE / "layout.json").read_bytes())
    for rel, entry in layout.items():
        target = (base / rel).resolve()
        if not target.is_relative_to(base):
            raise ValueError(rel)
        target.parent.mkdir(parents=True, exist_ok=True)
        if "members" in entry:
            rebuild(target, entry["members"])
        else:
            shutil.copyfile(source(entry["source"]), target)
        if digest(target) != entry["sha256"]:
            raise ValueError("Measurement reconstruction differs from the reference: " + rel)
    print(f"Verified {len(layout)} original files from the unpacked research data.", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New results directory outside reproduction/")
    parser.add_argument("--check-only", action="store_true", help="Verify all source files, arrays and reconstructed inputs")
    args = parser.parse_args()
    if not args.check_only and args.out is None:
        parser.error("--out is required for a complete run.")
    if args.out is not None:
        out = args.out.resolve()
        if out.exists() or out.is_relative_to(HERE):
            parser.error("Use an unused output path outside reproduction/.")
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="mbrs-") as temp:
        base = Path(temp).resolve()
        prepare(base)
        if args.check_only:
            return
        for script, params in [(base / "reproduce_all.py", ["--out", str(out)]), (HERE / "manuscript.py", [str(out)])]:
            subprocess.run([sys.executable, "-I", "-B", "-u", "-X", "utf8", str(script), *params],
                           cwd=base, env=env, check=True)
    print("PASS", out / "manuscript")

if __name__ == "__main__":
    main()
