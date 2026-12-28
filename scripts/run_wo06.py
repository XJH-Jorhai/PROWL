"""Isolated reruns of the four published-stage programs. Invoke as a script."""

import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/wo06_replications"
SCRIPTS = {
    "f": "run_wo03f_arena",
    "g": "run_wo03g_external_baselines",
    "h": "run_wo03h_los_carving",
    "i": "run_wo03i_physical_scaling",
}
LOCK = json.loads((ROOT / "paper/tables/illustrated_metrics.json").read_bytes())[
    "metrics_sha256"
]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf8",
    )


def snapshot(dest, inputs, command, packages):
    if git("status", "--porcelain"):
        raise RuntimeError("Commit inputs first")
    if dest.exists():
        raise FileExistsError(dest)
    dest.mkdir(parents=True)
    tracked = {}
    for p in inputs:
        p = Path(p).resolve()
        rel = p.relative_to(ROOT)
        tracked[rel.as_posix()] = sha(p)
        if (
            p.suffix in (".py", ".yaml", ".md", ".bib", ".toml", ".ps1")
            or rel.parts[0] == "configs"
        ):
            f = dest / "source" / rel
            f.parent.mkdir(exist_ok=True, parents=True)
            f.write_bytes(p.read_bytes())
    info = {
        "commit": git("rev-parse", "HEAD"),
        "start_utc": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "packages": {k: version(k) for k in packages},
        "command": command,
        "inputs": tracked,
    }
    save(dest / "input.json", info)
    return info


def oldfiles():
    files = {}
    for name, digest in LOCK.items():
        p = ROOT / "outputs" / "experiments" / name / "metrics.json"
        if sha(p) != digest:
            raise RuntimeError(name + " changed")
        files[name[:5]] = p
    return files


def outputs(dest):
    return {
        f.relative_to(dest).as_posix(): sha(f)
        for f in sorted(dest.rglob("*"))
        if f.is_file() and f.name not in {"receipt.json", "console.log", "run.log"}
    }


def check_inputs(record):
    for filename, digest in record["inputs"].items():
        if sha(ROOT / filename) != digest:
            raise RuntimeError(f"input drift {filename}")


def child(k, dest):
    import torch

    mod = importlib.import_module(SCRIPTS[k])
    historical = mod.OUT
    if dest.resolve() == historical.resolve() or not dest.is_relative_to(OUT):
        raise ValueError(dest)
    # Only change destinations in this child. g/h use the original hashed parents.
    mod.OUT = dest
    mod.FIG = dest / mod.FIG.relative_to(historical)
    if k == "f":
        mod.WEIGHTS = dest / "pnp_prior.pt"
        torch.set_num_threads(1)
        mod.train()
        mod.arena()
    else:
        mod.compute()
    mod.publish()
    data = json.loads((dest / "metrics.json").read_bytes())
    if data["report_script_sha256"] != sha(Path(mod.__file__)) or data["commit"] != git(
        "rev-parse", "HEAD"
    ):
        raise RuntimeError("report source mismatch")
    if len(data["scenes"]) != 3 or any(
        len(s["trials"]) != 3 for s in data["scenes"].values()
    ):
        raise ValueError("incomplete rerun")
    for name, hexdigest in data["artifacts"].items():
        if sha(dest / name) != hexdigest:
            raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="fghi")
    ap.add_argument("--child", choices=list(SCRIPTS))
    ap.add_argument("--attempt", type=int, default=1)
    args = ap.parse_args()
    if args.child:
        child(args.child, OUT / f"{args.child}{args.attempt}")
        return
    import torch

    files = oldfiles()
    extra = [
        ROOT / "outputs/experiments/wo03f_representation_arena/pnp_prior.pt",
        ROOT / "docs/literature/files/R07__2024__Inverse-k-Visibility.pdf",
    ]
    inputs = [
        *files.values(),
        *extra,
        *[
            ROOT / p
            for p in git(
                "ls-files", "src", "scripts", "simulation", "configs", "data/manifests"
            ).splitlines()
            if p.endswith((".py", ".yaml", ".json", ".ps1"))
        ],
        ROOT / "experiments/WO06.md",
    ]
    errors = []
    for k in args.cases:
        if k not in SCRIPTS:
            raise ValueError(k)
        dest = OUT / f"{k}{args.attempt}"
        start = time.monotonic()
        cmd = ["scripts/run_wo06.py", "--child", k, "--attempt", str(args.attempt)]
        info = snapshot(
            dest, inputs, cmd, ["torch", "scipy", "numpy", "matplotlib", "pillow"]
        )
        print(dest, "start", flush=True)
        rc = 1
        try:
            with (dest / "console.log").open("w", encoding="utf8") as log:
                rc = subprocess.run(
                    [sys.executable, "-B", "-u", *cmd],
                    check=False,
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                ).returncode
            check_inputs(info)
            oldfiles()
            if rc:
                raise RuntimeError(f"child {k} failed, inspect console.log")
        except (OSError, RuntimeError, ValueError):
            errors.append(k)
            traceback.print_exc()
        save(
            dest / "receipt.json",
            {
                "commit": info["commit"],
                "exit_code": rc,
                "passed": k not in errors,
                "device": torch.cuda.get_device_name(),
                "cuda": torch.version.cuda,
                "seconds": time.monotonic() - start,
                "output_hashes": outputs(dest),
                "console_sha256": sha(dest / "console.log"),
            },
        )
        print(dest, "complete", rc, round(time.monotonic() - start, 1), flush=True)
    if errors:
        raise SystemExit(str(errors))


if __name__ == "__main__":
    main()
