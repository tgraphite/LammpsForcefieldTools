"""Prepare backend-neutral bonded parameters from topology and geometry.

The classic path has three layers:

1. deterministic starting values from the current geometry;
2. an override from the packaged GAFF parameter library (when available);
3. policy handling for terms that remain generic (missing torsions and
   impropers), plus the optional current_geometry mode that pins equilibrium
   values to the input geometry while keeping the library force constants.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..domain.parameters import (
    AngleParameter,
    BondParameter,
    DihedralParameter,
    ImproperParameter,
    ParameterSet,
)
from ..domain.structure import Structure
from ..errors import ParameterError
from ..forcefields.reference import ReferenceParameters
from ..forcefields.uff_rules import Environment
from .hessian import hessian_bond_scale

_GENERIC_PREFIXES = ("classic:", "generic:", "uff:")
_TORSION_POLICIES = {"error", "allow", "estimate"}
_IMPROPER_POLICIES = {"omit", "amber", "k10"}


def _is_generic(source: str) -> bool:
    return source.startswith(_GENERIC_PREFIXES)


def parameterize(
    structure: Structure,
    params: ParameterSet,
    *,
    mode: str = "classic",
    hessian: np.ndarray | None = None,
    hessian_method: str = "seminario",
    current_geometry: bool = False,
    parameter_policy: str = "complete",
    missing_torsion: str | None = None,
    missing_improper: str | None = None,
) -> ParameterSet:
    if parameter_policy not in {"complete", "strict", "permissive"}:
        raise ParameterError(f"unsupported parameter policy {parameter_policy!r}")
    if parameter_policy == "strict" and (missing_torsion == "allow" or missing_improper is not None):
        raise ParameterError("strict policy cannot be combined with omission or improper fallback options")
    missing_torsion = missing_torsion or ("allow" if parameter_policy == "permissive" else "estimate")
    missing_improper = missing_improper or ("omit" if parameter_policy == "permissive" else "amber")
    params.metadata["parameter_policy"] = parameter_policy
    if mode not in {"classic", "hessian"}:
        raise ParameterError(f"unsupported parameter mode {mode!r}")
    if missing_torsion not in _TORSION_POLICIES:
        raise ParameterError(f"unsupported missing-torsion policy {missing_torsion!r}")
    if missing_improper not in _IMPROPER_POLICIES:
        raise ParameterError(f"unsupported missing-improper policy {missing_improper!r}")
    params.parameter_mode = mode
    if mode == "hessian" and hessian is None:
        raise ParameterError("hessian parameter mode requires a Hessian artifact or a QC backend that can generate one")
    manual_value = params.metadata.get("manual_parameters", {})
    manual = manual_value if isinstance(manual_value, dict) else {}

    params.bond_parameters.clear()
    params.angle_parameters.clear()
    params.dihedral_parameters.clear()
    params.improper_parameters.clear()

    for bond in structure.bonds:
        distance = _bond_distance(structure, bond.i, bond.j, bond.image_shift)
        manual_entry = _find_manual(
            manual.get("bonds", {}),
            tuple(structure.atom(index).atom_type or "" for index in (bond.i, bond.j)),
            reverse=True,
        )
        if manual_entry is not None:
            force_constant = float(manual_entry["k"])
            distance = float(manual_entry["r0"])
            source = "manual"
        elif mode == "hessian":
            force_constant = hessian_bond_scale(structure, bond.i, bond.j, bond.image_shift, hessian, hessian_method)  # type: ignore[arg-type]
            source = f"hessian:{hessian_method}"
        else:
            force_constant = 0.0
            source = "generic:bond"
        params.bond_parameters.append(BondParameter(distance, force_constant, "harmonic", source))

    singular_angles = set()
    for angle in structure.angles:
        value = _angle_degrees(structure, angle.atom_images, angle.atoms)
        if min(value, 180 - value) < 1.0:
            singular_angles.update((angle.atoms, angle.atoms[::-1]))
        manual_entry = _find_manual(
            manual.get("angles", {}),
            tuple(structure.atom(index).atom_type or "" for index in angle.atoms),
            reverse=True,
        )
        if manual_entry is not None:
            params.angle_parameters.append(
                AngleParameter(
                    float(manual_entry["theta0"]),
                    float(manual_entry["k"]),
                    str(manual_entry.get("function", "harmonic")),
                    "manual",
                )
            )
        else:
            params.angle_parameters.append(AngleParameter(value, 0.0, "harmonic", "generic:angle"))

    for dihedral in structure.dihedrals:
        manual_entry = _find_manual(
            manual.get("dihedrals", {}),
            tuple(structure.atom(index).atom_type or "" for index in dihedral.atoms),
            reverse=True,
        )
        if manual_entry is not None:
            terms = _manual_terms(manual_entry)
            params.dihedral_parameters.append(
                DihedralParameter(
                    terms[0][2],
                    terms[0][0],
                    terms[0][1],
                    str(manual_entry.get("function", "fourier")),
                    "manual",
                    1.0,
                    terms=terms,
                )
            )
            continue
        params.dihedral_parameters.append(DihedralParameter(0.0, 0.0, 1, "fourier", "generic:torsion"))

    for improper in structure.impropers:
        manual_entry = _find_manual(
            manual.get("impropers", {}),
            tuple(structure.atom(index).atom_type or "" for index in improper.atoms),
            reverse=True,
        )
        if manual_entry is not None:
            params.improper_parameters.append(
                ImproperParameter(
                    float(manual_entry.get("phase", 0.0)),
                    float(manual_entry["k"]),
                    int(manual_entry.get("periodicity", 2)),
                    "cvff",
                    "manual",
                )
            )
        else:
            params.improper_parameters.append(ImproperParameter(0.0, 10.0, 2, "cvff", "classic:planarity_guess"))

    _assign_parameter_ids(structure)

    if params.force_field != "manual":
        reference = ReferenceParameters.discover()
        if reference is not None:
            reference.apply(structure, params, bonded=mode == "classic")

    if parameter_policy == "strict":
        missing = {k: v["generic"] for k, v in _audit(params).items() if v["generic"]}
        if missing or any(t.source.startswith("uff") for t in params.atom_types.values()):
            raise ParameterError(
                f"strict parameter policy rejects estimates (unmatched bonded counts: {missing}, check UFF types)",
                hint="supply manual parameters or use --parameter-policy complete",
            )
    if params.force_field != "manual":
        _estimate_unmatched(structure, params)
    if current_geometry:
        _apply_current_geometry(structure, params)

    omitted_torsions = _resolve_missing_torsions(structure, params, missing_torsion, singular_angles)
    omitted_impropers = _resolve_missing_impropers(structure, params, missing_improper)
    params.metadata["current_geometry"] = bool(current_geometry)
    params.metadata["missing_torsion_policy"] = missing_torsion
    params.metadata["missing_improper_policy"] = missing_improper
    params.metadata["omitted_terms"] = {"dihedrals": omitted_torsions, "impropers": omitted_impropers}

    _assign_parameter_ids(structure)
    params.metadata["parameter_counts"] = {
        "bonds": len(params.bond_parameters),
        "angles": len(params.angle_parameters),
        "dihedrals": len(params.dihedral_parameters),
        "impropers": len(params.improper_parameters),
    }
    params.metadata["parameter_audit"] = _audit(params)

    if params.force_field == "manual":
        if any(value.get("generic") for value in params.metadata["parameter_audit"].values()):
            raise ParameterError("manual force field requires explicit bonded parameters; generic guesses are disabled")

    for warning in _parameter_warnings(params, omitted_torsions, omitted_impropers):
        params.warnings.append(warning)
        structure.add_warning(
            str(warning["code"]),
            str(warning["message"]),
            **{key: value for key, value in warning.items() if key not in {"code", "message"}},
        )
    return params


def _estimate_unmatched(structure: Structure, params: ParameterSet) -> None:
    env = Environment(structure)
    for b, value in zip(structure.bonds, params.bond_parameters, strict=True):
        if _is_generic(value.source):
            value.r0, value.k = env.bond(b.i, b.j)
            value.source = "uff:bond"
    for term, value in zip(structure.angles, params.angle_parameters, strict=True):
        if _is_generic(value.source):
            value.theta0, value.k = env.angle(term.atoms, value.theta0)
            value.source = "uff:harmonic_angle"
    for term, value in zip(structure.dihedrals, params.dihedral_parameters, strict=True):
        if _is_generic(value.source):
            value.k, value.periodicity, value.phase = env.torsion(term.atoms)
            value.terms = ((value.k, value.periodicity, value.phase),)
            value.source = "uff:torsion_estimate"


def _manual_terms(entry: dict[str, Any]) -> tuple[tuple[float, int, float], ...]:
    raw = entry.get("terms")
    if isinstance(raw, list) and raw:
        terms = []
        for item in raw:
            if isinstance(item, dict):
                terms.append((float(item["k"]), int(item.get("periodicity", 1)), float(item.get("phase", 0.0))))
            else:
                values = list(item)
                terms.append((float(values[0]), int(values[1]), float(values[2])))
        return tuple(terms)
    return ((float(entry["k"]), int(entry.get("periodicity", 1)), float(entry.get("phase", 0.0))),)


def _apply_current_geometry(structure: Structure, params: ParameterSet) -> None:
    for bond, parameter in zip(structure.bonds, params.bond_parameters):
        parameter.r0 = _bond_distance(structure, bond.i, bond.j, bond.image_shift)
    for angle, parameter in zip(structure.angles, params.angle_parameters):
        parameter.theta0 = _angle_degrees(structure, angle.atom_images, angle.atoms)


def _resolve_missing_torsions(
    structure: Structure, params: ParameterSet, policy: str, singular_angles: set[tuple[int, ...]]
) -> list[int]:
    if params.force_field == "manual":
        # Manual mode has its own strict check below (generic terms raise).
        return []
    keep_terms = []
    keep_parameters = []
    omitted: list[int] = []
    missing: list[str] = []
    reasons = {"linear": 0, "allowed": 0}
    for index, (term, parameter) in enumerate(zip(structure.dihedrals, params.dihedral_parameters), start=1):
        linear = term.atoms[:3] in singular_angles or term.atoms[1:] in singular_angles
        if parameter.source == "manual" or (not linear and not _is_generic(parameter.source)):
            keep_terms.append(term)
            keep_parameters.append(parameter)
            continue
        if policy == "allow" or linear:
            omitted.append(index)
            if linear:
                reasons["linear"] += 1
            else:
                reasons["allowed"] += 1
            continue
        if policy == "estimate":
            keep_terms.append(term)
            keep_parameters.append(parameter)
            continue
        missing.append("-".join(structure.atom(atom).atom_type or "?" for atom in term.atoms))
    if missing:
        preview = ", ".join(missing[:8])
        suffix = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
        raise ParameterError(
            f"{len(missing)} dihedral(s) have no GAFF parameter: {preview}{suffix}",
            hint="use --parameter-policy complete or supply a manual parameter file",
        )
    structure.dihedrals = keep_terms
    params.dihedral_parameters = keep_parameters
    params.metadata["omitted_dihedral_reasons"] = reasons
    return omitted


def _resolve_missing_impropers(structure: Structure, params: ParameterSet, policy: str) -> list[int]:
    if params.force_field == "manual" or policy == "k10":
        return []
    keep_terms = []
    keep_parameters = []
    omitted: list[int] = []
    for index, (term, parameter) in enumerate(zip(structure.impropers, params.improper_parameters), start=1):
        if not _is_generic(parameter.source):
            keep_terms.append(term)
            keep_parameters.append(parameter)
            continue
        if policy == "omit":
            omitted.append(index)
            continue
        parameter.k = 1.1
        parameter.phase = 180.0
        parameter.periodicity = 2
        parameter.source = "generic:amber_sp2"
        keep_terms.append(term)
        keep_parameters.append(parameter)
    structure.impropers = keep_terms
    params.improper_parameters = keep_parameters
    return omitted


def _assign_parameter_ids(structure: Structure) -> None:
    for index, term in enumerate(structure.angles, start=1):
        term.parameter_id = index
    for index, term in enumerate(structure.dihedrals, start=1):
        term.parameter_id = index
    for index, term in enumerate(structure.impropers, start=1):
        term.parameter_id = index
    for index, term in enumerate(structure.pairs, start=1):
        term.parameter_id = index


def _audit(params: ParameterSet) -> dict[str, dict[str, int]]:
    audit: dict[str, dict[str, int]] = {}
    for kind, values in (
        ("bonds", params.bond_parameters),
        ("angles", params.angle_parameters),
        ("dihedrals", params.dihedral_parameters),
        ("impropers", params.improper_parameters),
    ):
        total = len(values)
        generic = sum(1 for value in values if _is_generic(value.source))
        audit[kind] = {"total": total, "generic": generic, "matched": total - generic}
    return audit


def _parameter_warnings(
    params: ParameterSet, omitted_torsions: list[int], omitted_impropers: list[int]
) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    if omitted_torsions:
        reasons = params.metadata.get("omitted_dihedral_reasons", {})
        code = "PARAMETER_TORSION_OMITTED"
        message = f"{len(omitted_torsions)} torsions omitted ({reasons.get('linear', 0)} near-linear)"
        warnings.append(
            {
                "code": code,
                "message": message,
                "term_kind": "dihedrals",
                "term_indices": omitted_torsions,
            }
        )
    if omitted_impropers:
        warnings.append(
            {
                "code": "PARAMETER_IMPROPER_OMITTED",
                "message": f"{len(omitted_impropers)} improper(s) without a GAFF parameter were omitted",
                "term_kind": "impropers",
                "term_indices": omitted_impropers,
            }
        )
    for kind, values in (
        ("bonds", params.bond_parameters),
        ("angles", params.angle_parameters),
        ("dihedrals", params.dihedral_parameters),
        ("impropers", params.improper_parameters),
    ):
        indices = [i for i, value in enumerate(values, 1) if _is_generic(value.source)]
        if indices:
            warnings.append(
                {
                    "code": "PARAMETER_GENERIC_GUESS",
                    "message": f"{len(indices)} {kind} estimated ({', '.join(sorted({v.source for v in values if _is_generic(v.source)}))})",
                    "term_kind": kind,
                    "term_indices": indices,
                }
            )
    return warnings


def _find_manual(mapping: object, actual: tuple[str, ...], *, reverse: bool) -> dict[str, Any] | None:
    if not isinstance(mapping, dict):
        return None
    candidates = ["-".join(actual)]
    if reverse:
        candidates.append("-".join(reversed(actual)))
    for candidate in candidates:
        value = mapping.get(candidate)
        if isinstance(value, dict):
            return value
    return None


def lifted_position(structure: Structure, atom_index: int, image: tuple[int, int, int]) -> np.ndarray:
    position = structure.atom(atom_index).position
    if structure.cell is not None:
        return position + structure.cell.image_vector(image)
    return position.copy()


def _bond_distance(structure: Structure, i: int, j: int, shift: tuple[int, int, int]) -> float:
    vector = lifted_position(structure, j, shift) - lifted_position(structure, i, (0, 0, 0))
    return float(np.linalg.norm(vector))


def _angle_degrees(structure: Structure, images: tuple[tuple[int, int, int], ...], atoms: tuple[int, ...]) -> float:
    points = [lifted_position(structure, atom, image) for atom, image in zip(atoms, images)]
    first = points[0] - points[1]
    second = points[2] - points[1]
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    if denominator < 1.0e-12:
        return 109.5
    cosine = float(np.dot(first, second)) / denominator
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _dihedral_degrees(structure: Structure, images: tuple[tuple[int, int, int], ...], atoms: tuple[int, ...]) -> float:
    p0, p1, p2, p3 = [lifted_position(structure, atom, image) for atom, image in zip(atoms, images)]
    b0, b1, b2 = p1 - p0, p2 - p1, p3 - p2
    b1_unit = b1 / max(np.linalg.norm(b1), 1.0e-15)
    v = b0 - np.dot(b0, b1_unit) * b1_unit
    w = b2 - np.dot(b2, b1_unit) * b1_unit
    return math.degrees(math.atan2(float(np.dot(np.cross(b1_unit, v), w)), float(np.dot(v, w))))
