"""Local WO-06 evidence bundles. Paths are project-relative."""

import argparse
import json
import sys
import time
import traceback
from contextlib import contextmanager

from run_wo06 import ROOT, check_inputs, outputs, save, sha, snapshot

HOME = ROOT / "outputs/experiments"
CFG = ROOT / "configs/wo06_holdout.yaml"
PLAN = json.loads(CFG.read_bytes())
DEFAULT = HOME / "wo06_bank/attempt1"


def inputs():
    return [
        CFG,
        ROOT / "experiments/WO06-design.md",
        ROOT / "scripts/wo06.ps1",
        ROOT / "scripts/run_wo06.py",
        ROOT / "scripts/wo06_evidence.py",
    ]


def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, default=1)
    return parser


def verified(path):
    record = json.loads((path / "receipt.json").read_bytes())
    if not record["ok"]:
        raise RuntimeError(path)
    for k, digest in record["outputs"].items():
        if sha(path / k) != digest:
            raise RuntimeError(path / k)
    return path


@contextmanager
def evidence(slug, attempt, extra, rt=False):
    dest = HOME / f"wo06_{slug}" / f"attempt{attempt}"
    argv = [sys.argv[0], *sys.argv[1:]]
    packages = ["numpy", "scipy"] + (
        ["sionna-rt", "mitsuba", "drjit"] if rt else ["torch"]
    )
    sources = inputs() + [ROOT / argv[0], *extra]
    if not rt:
        sources += list((ROOT / "src/prowl_tomo").rglob("*.py"))
        sources += list((ROOT / "configs").glob("*.yaml"))
    record = snapshot(dest, sources, argv, packages)
    start = time.time()
    ok = False
    try:
        yield dest
        check_inputs(record)
        ok = True
    except BaseException:
        (dest / "trace.txt").write_text(traceback.format_exc(), encoding="utf8")
        raise
    finally:
        save(
            dest / "receipt.json",
            {"ok": ok, "elapsed_s": time.time() - start, "outputs": outputs(dest)},
        )
