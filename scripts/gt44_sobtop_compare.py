#!/usr/bin/env python3
"""L5: Sobtop parameter-consistency end-to-end (GROMACS only).

For each case with a checked-in Sobtop reference ``.itp``, generate our
GROMACS topology under the same intent (same typing, classic prebuilt
parameters, input charges matching the reference's NO_CHARGES) and compare
every parameter record.  See docs/PROJECT_STATUS.md for the validation matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from lft.backends.gromacs import write_gromacs
from lft.charges.dispatcher import assign_charges
from lft.forcefields.matching import assign_force_field
from lft.io.loaders import load_structure
from lft.parameterize.classic import parameterize
from lft.topology import enumerate_terms, infer_bonds

TOL = {
    "r0_nm": 1e-4,
    "k_rel": 1e-3,
    "theta_deg": 1e-3,
    "phase_deg": 1e-3,
    "sigma_nm": 1e-4,
    "eps_rel": 1e-3,
}

# (gt_dir, our_input, force_field, note)
REGISTRY = [
    (
        "Methyl_benzoate_g4",
        "references/sobtop/examples/Methyl_benzoate/Methyl_benzoate.mol2",
        "gaff+uff",
        "aromatic ester, gaff+uff classic",
    ),
]


def parse_itp(path: Path) -> dict:
    section = None
    out: dict = {
        "atomtypes": {},
        "atoms": {},
        "bonds": [],
        "angles": [],
        "dihedrals": [],
        "impropers": [],
        "pairs": set(),
    }
    for raw in path.read_text(errors="replace").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[]").strip().lower()
            continue
        fields = line.split()
        if section == "atomtypes" and len(fields) >= 7 and not line.startswith(";"):
            name, sigma, eps = fields[0], fields[5], fields[6]
            out["atomtypes"][name] = {"sigma_nm": float(sigma), "eps_kj": float(eps)}
        elif section == "atoms" and len(fields) >= 8:
            out["atoms"][int(fields[0])] = fields[1]
        elif section == "bonds" and len(fields) >= 5:
            if fields[2] != "1":
                raise ValueError(f"unexpected bond function {line}")
            out["bonds"].append((int(fields[0]), int(fields[1]), float(fields[3]), float(fields[4])))
        elif section == "angles" and len(fields) >= 6:
            if fields[3] != "1":
                raise ValueError(f"unexpected angle function {line}")
            out["angles"].append((int(fields[0]), int(fields[1]), int(fields[2]), float(fields[4]), float(fields[5])))
        elif section == "dihedrals" and len(fields) >= 8:
            rec = (
                int(fields[0]),
                int(fields[1]),
                int(fields[2]),
                int(fields[3]),
                int(fields[4]),
                float(fields[5]),
                float(fields[6]),
                int(fields[7]),
            )
            if rec[4] == 4:
                out["impropers"].append(rec[:4] + rec[5:])
            else:
                out["dihedrals"].append(rec)
        elif section == "pairs" and len(fields) >= 3:
            out["pairs"].add((int(fields[0]), int(fields[1])))
    return out


def run_ours(input_path: str, ff: str, outdir: Path) -> dict:
    mol = load_structure(ROOT / input_path)
    for atom in mol.atoms:
        atom.charge = 0.0
        atom.charge_source = "input"
    if not mol.bonds:
        infer_bonds(mol)
    enumerate_terms(mol)
    params = assign_force_field(mol, ff, source_path=str(ROOT / input_path), workdir=str(outdir))
    params = parameterize(mol, params, mode="classic")
    assign_charges(mol, "input", net_charge=0, charge_file=None, workdir=outdir)
    write_gromacs(mol, params, outdir)
    return parse_itp(outdir / f"{mol.name}.itp")


def rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def compare_itp(ours: dict, ref: dict) -> dict:
    issues: list[dict] = []
    if ours["atoms"] != ref["atoms"] or not ref["atoms"]:
        issues.append({"kind": "atoms"})
    # Compare complete Fourier multisets, including function and multiplicity.
    for section, size in (("bonds", 2), ("angles", 3), ("dihedrals", 4), ("impropers", 4)):

        def records(data, section=section, size=size):
            result = []
            for row in data[section]:
                ids = row[:size]
                key = ids if section == "impropers" else min(ids, ids[::-1])
                if size == 4:
                    key += row[size:-3] + (row[-1],)
                    value, k = row[-3:-1]
                else:
                    value, k = row[-2:]
                result.append((key, value, k))
            return sorted(result)

        observed = records(ours)
        expected = records(ref)
        if len(observed) != len(expected):
            issues.append({"kind": section + "_count", "ours": len(observed), "ref": len(expected)})
        tol = TOL[{2: "r0_nm", 3: "theta_deg", 4: "phase_deg"}[size]]
        for left, right in zip(observed, expected):
            if left[0] != right[0] or not all(math.isfinite(x) for x in (*left[1:], *right[1:])) or abs(left[1] - right[1]) > tol or rel_diff(left[2], right[2]) > TOL["k_rel"]:
                issues.append({"kind": section, "ours": left, "ref": right})

    for name in set(ours["atomtypes"]) | set(ref["atomtypes"]):
        if name not in ref["atomtypes"] or name not in ours["atomtypes"]:
            issues.append({"kind": "atomtype_missing", "name": name})
            continue
        o, r = ours["atomtypes"][name], ref["atomtypes"][name]
        if not all(math.isfinite(v) for v in (o["sigma_nm"], r["sigma_nm"], o["eps_kj"], r["eps_kj"])) or abs(o["sigma_nm"] - r["sigma_nm"]) > TOL["sigma_nm"] or rel_diff(o["eps_kj"], r["eps_kj"]) > TOL["eps_rel"]:
            issues.append({"kind": "lj", "name": name, "ours": o, "ref": r})

    if ours["pairs"] != ref["pairs"]:
        issues.append(
            {
                "kind": "pairs",
                "ours_only": sorted(ours["pairs"] - ref["pairs"]),
                "ref_only": sorted(ref["pairs"] - ours["pairs"]),
            }
        )

    return {"issues": issues, "known_limitations": [], "pass": not issues}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", default=str(ROOT / "_scratch" / "gt44_sobtop"))
    args = parser.parse_args()

    outdir = Path(args.scratch).resolve()
    results = []
    for gt_dir, input_path, ff, note in REGISTRY:
        ref_path = ROOT / "references" / "sobtop" / "gt" / gt_dir
        itp = next(ref_path.glob("*.itp"))
        work = outdir / gt_dir
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        ours = run_ours(input_path, ff, work)
        ref = parse_itp(itp)
        comp = compare_itp(ours, ref)
        comp.update({"id": gt_dir, "input": input_path, "ff": ff, "note": note})
        results.append(comp)
        status = "PASS" if comp["pass"] else "FAIL"
        print(
            f"[{status}] {gt_dir}: {len(comp['issues'])} hard discrepancies, {len(comp['known_limitations'])} known_limitations"
        )
        for issue in comp["issues"][:20]:
            print(f"    - {issue}")
        for lim in comp["known_limitations"][:10]:
            print(f"    ~ known: {lim}")

    (outdir / "sobtop_compare.json").write_text(json.dumps(results, indent=2, default=str))
    print(f"sobtop_compare: {sum(1 for r in results if r['pass'])}/{len(results)} passed")
    return 0 if results and all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
