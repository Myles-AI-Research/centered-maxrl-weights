"""Check the positive Lean assembly or both deliberately rejected edits."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import subprocess

BASE = Path(__file__).resolve().parent
FILES = "Centered Positive Moments FullMoment Reversal Obstruction Distinguish"
NEG = "Centered Distinguish NegativeDegree NegativeCenter"
CORE = "centered_mean raw_mean logit_second all_success all_failure two_point count_witness unit_response sparse_error conditional_second distinguish"
MORE = """MaxRL.Positive.high_difference MaxRL.Positive.finite_obstruction
MaxRL.Positive.positive_obstruction MaxRL.Positive.geometric_sandwich
ScoreEnvelope.envelope ScoreEnvelope.attained MaxRL.Cost.full_moment Reversal.exactReversal
Reversal.uniformReversal Nine.noNine"""
AX = "[propext, Classical.choice, Quot.sound]"


def assemble(negative):
    parts = [(BASE / (s+".lean")).read_bytes() for s in (NEG if negative else FILES).split()]
    source = b"\n".join(b if i == 0 else b.removeprefix(b"import Std") for i, b in enumerate(parts))
    if re.search(rb"\b(sorry|admit|axiom|unsafe|native_decide)\b", source):
        raise ValueError("Unexpected proof shortcut or declaration")
    return source


def verify(out, status, negative):
    names = ["MaxRL."+k for k in CORE.split()]
    if not negative:
        names += MORE.split()
    for name in names:
        ax = "[propext]" if name == "Reversal.exactReversal" else AX
        msg = "depends on axioms: " + ax
        if name == "MaxRL.all_failure":
            msg = "does not depend on any axioms"
        if out.splitlines().count(f"'{name}' {msg}") != 1:
            raise RuntimeError(f"Failed to confirm {name}")
    errors = re.findall(r"\berror(?:\([^)]*\))?:", out)
    if status != int(negative) or len(errors) != 2 * int(negative) or "warning" in out:
        raise RuntimeError("Unexpected Lean exit or diagnostics")
    if negative:
        for bad in ("mixedMean = prediction 2", "directMean = prediction 1"):
            msg = ("error: Type mismatch\n  proposed\nhas type\n  "+bad+
                   "\nbut is expected to have type\n  mixedMean = prediction 1")
            if out.count(msg) != 1:
                raise RuntimeError("Expected rejection absent: " + bad)
    print("Checked", len(names), "axiom reports and", 2 * int(negative), "expected rejections")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--negative", action="store_true")
    args = parser.parse_args()
    source = assemble(args.negative)
    print("Assembly SHA-256", sha256(source).hexdigest(), flush=True)
    with TemporaryDirectory(prefix="maxrl-", dir=BASE) as folder:
        path = Path(folder) / "Check.lean"
        path.write_bytes(source)
        r = subprocess.run([os.environ.get("LEAN", "lean"), "-j1", "-M1500", path.name],
                           cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding="utf8")
        print(r.stdout, end="")
        verify(r.stdout, r.returncode, args.negative)


if __name__ == "__main__":
    main()
