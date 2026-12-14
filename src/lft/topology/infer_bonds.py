"""Connectivity inference and periodic image-shift normalization."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from ..domain.structure import Structure
from ..domain.topology import Bond
from ..errors import ValidationError
from ..forcefields.tables import COVALENT_RADII, IONIC_METALS, MAX_VALENCE


@dataclass(frozen=True, slots=True)
class BondCandidate:
    distance: float
    i: int
    j: int
    shift: tuple[int, int, int]


def assign_image_shifts(structure: Structure) -> None:
    """Fill the canonical minimum-image shift for each existing bond."""

    if structure.cell is None:
        return
    for bond in structure.bonds:
        if bond.shift_explicit:
            continue
        displacement = structure.atom(bond.j).position - structure.atom(bond.i).position
        bond.image_shift = structure.cell.nearest_shift(displacement)


def infer_bonds(structure: Structure, *, factor: float = 1.20) -> list[Bond]:
    """Infer covalent bonds using radii, distance ordering, and valence limits.

    Explicit connectivity is intentionally not replaced.  The caller should
    invoke this function only for formats without reliable bond records.
    """

    if structure.bonds:
        assign_image_shifts(structure)
        return structure.bonds
    candidates = _nearby_bonds(structure, factor)
    candidates.sort(key=lambda candidate: (candidate.distance, candidate.i, candidate.j, candidate.shift))
    valence = {atom.index: 0.0 for atom in structure.atoms}
    bonds: list[Bond] = []
    for candidate in candidates:
        order = 1.0
        element_i = structure.atom(candidate.i).element
        element_j = structure.atom(candidate.j).element
        max_i = MAX_VALENCE.get(element_i, 0)
        max_j = MAX_VALENCE.get(element_j, 0)
        # In crystal coordination environments a halide can be shared by
        # several metal centers.  Treat metal-halide contacts as coordination
        # edges rather than enforcing the molecular valence of an isolated ion.
        if element_i in {"F", "Cl", "Br", "I"} and element_j == "Fe":
            max_i = 10**6
        if element_j in {"F", "Cl", "Br", "I"} and element_i == "Fe":
            max_j = 10**6
        if max_i == 0 or max_j == 0:
            continue
        if (
            valence[candidate.i] + (2 if candidate.i == candidate.j else 1) * order > max_i
            or valence[candidate.j] + order > max_j
        ):
            continue
        bonds.append(Bond(candidate.i, candidate.j, order, candidate.shift, source="inferred", shift_explicit=True))
        valence[candidate.i] += order
        valence[candidate.j] += order
    structure.bonds = sorted(bonds, key=lambda bond: bond.key)
    return structure.bonds


def _nearby_bonds(structure: Structure, factor: float) -> list[BondCandidate]:
    """Radius search over a wrapped cell and its face/edge/corner halos."""
    xyz = structure.coordinates
    radii = np.array([COVALENT_RADII.get(a.element, 0.0) for a in structure.atoms])
    reach = 2 * factor * max(radii, default=0.0)
    if not reach:
        return []
    cell = structure.cell
    wraps = np.zeros_like(xyz, dtype=int)
    extent = np.zeros(3, dtype=int)
    if cell:
        inverse = np.linalg.inv(cell.matrix)
        frac = xyz @ inverse.T
        wraps = np.floor(frac).astype(int) * cell.pbc
        xyz = xyz - wraps @ cell.matrix.T
        frac -= wraps
        halo = reach * np.linalg.norm(inverse, axis=1)
        extent = np.ceil(halo).astype(int) * cell.pbc
        if any(extent > 16):
            raise ValidationError("cell too thin for bond inference, check lattice units")
    tree = cKDTree(xyz)
    candidates = []
    ids = np.arange(len(xyz))
    for image in product(*(range(-k, k + 1) for k in extent)):
        if image < (0, 0, 0):
            continue
        if not any(image):
            pairs = tree.query_pairs(reach, output_type="ndarray")
            offset = np.zeros(3)
        else:
            offset = cell.image_vector(image)
            mask = np.ones(len(xyz), dtype=bool)
            for k, t in enumerate(image):
                if t:
                    mask &= (frac[:, k] + t >= -halo[k]) & (frac[:, k] + t <= 1 + halo[k])
            subset = ids[mask]
            if not len(subset):
                continue
            hits = tree.query_ball_point(xyz[subset] + offset, reach)
            pairs = [(i, j) for j, neighbors in zip(subset, hits) for i in neighbors]
        for i, j in pairs:
            if not radii[i] or not radii[j]:
                continue
            distance = float(np.linalg.norm(xyz[j] + offset - xyz[i]))
            if not 0.35 <= distance <= factor * (radii[i] + radii[j]):
                continue
            if _skip_ionic_pair(structure.atoms[i].element, structure.atoms[j].element):
                continue
            shift = tuple(int(x) for x in image + wraps[i] - wraps[j])
            if i > j:
                i, j = j, i
                shift = tuple(-x for x in shift)
            candidates.append(BondCandidate(distance, int(i) + 1, int(j) + 1, shift))
    return candidates


def _skip_ionic_pair(element_i: str, element_j: str) -> bool:
    """Do not turn common salt contacts into covalent bonds."""

    if element_i in IONIC_METALS and element_j in IONIC_METALS:
        return True
    ionic_anions = {"F", "Cl", "Br", "I", "O", "S"}
    if (element_i in IONIC_METALS and element_j in ionic_anions) or (
        element_j in IONIC_METALS and element_i in ionic_anions
    ):
        return True
    return False


def validate_image_shifts(structure: Structure) -> None:
    if structure.cell is None:
        if any(any(bond.image_shift) for bond in structure.bonds):
            raise ValidationError("non-periodic structure contains an image-shifted bond")
        return
    for bond in structure.bonds:
        if any(not periodic and value != 0 for value, periodic in zip(bond.image_shift, structure.cell.pbc)):
            raise ValidationError(f"bond {bond.i}-{bond.j} shifts a non-periodic dimension")
