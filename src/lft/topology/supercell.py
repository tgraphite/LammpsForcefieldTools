"""Make periodic paths through three bonds representable by plain atom IDs."""

from __future__ import annotations

from dataclasses import replace
from math import prod

import numpy as np

from ..domain.structure import Cell, Structure
from ..domain.topology import Bond
from ..errors import ValidationError


def expand_if_needed(s: Structure) -> None:
    cell = s.cell
    if cell is None or not s.bonds or not any(cell.pbc):
        return
    # All 1-2, 1-3 and 1-4 paths must use the intended image, even when
    # there is only ONE path to an ID. Otherwise an engine can exclude or
    # scale a different interaction. The six-step bound skips large cells.
    indices = np.asarray([(b.i - 1, b.j - 1) for b in s.bonds])
    xyz = s.coordinates
    inverse = np.linalg.inv(cell.matrix)
    delta = xyz[indices[:,1]]-xyz[indices[:,0]]
    vectors=delta + np.asarray([b.image_shift for b in s.bonds])@cell.matrix.T
    if not np.isfinite(vectors).all():
        raise ValidationError("nonfinite bond displacement")
    reciprocal=np.linalg.norm(inverse,axis=1)*cell.pbc
    if np.max(np.linalg.norm(vectors,axis=1))*6*max(reciprocal)<1-1e-9:
        return
    # Dynamic programming: extremal displacement of any walk of <=3
    # bonds ending at each atom. Include backtracking and self-image edges.
    fractions=vectors@inverse.T
    start,end=indices.T
    extent=np.zeros((s.natoms,3))
    for _ in range(3):
        following=extent.copy()
        np.maximum.at(following,end,extent[start]+fractions)
        np.maximum.at(following,start,extent[end]-fractions)
        extent=following
    span=extent.max(axis=0)
    if not np.allclose(cell.matrix,np.diag(np.diag(cell.matrix))):
        # A skew lattice's nearest-image domain is not a fractional cube.
        # Use the reciprocal face heights and a conservative path bound.
        radius=np.zeros(s.natoms)
        lengths=np.linalg.norm(vectors,axis=1)
        for _ in range(3):
            following=radius.copy()
            np.maximum.at(following,end,radius[start]+lengths)
            np.maximum.at(following,start,radius[end]+lengths)
            radius=following
        span=np.maximum(span,reciprocal*radius.max())
    factors=[int(2*span[i]+1e-9)+1 if cell.pbc[i] else 1 for i in range(3)]
    copies = prod(factors)
    if copies == 1:
        return
    if copies * s.natoms > 2_000_000:
        raise ValidationError(
            f"periodic image conflicts require {copies} copies, check image_shift and cell dimensions"
        )
    n = s.natoms
    atoms = []
    bonds = []
    dims = tuple(factors)
    for replica, ix in enumerate(np.ndindex(dims)):
        offset = cell.image_vector(ix)
        atoms.extend(replace(a, index=a.index + n * replica, position=a.position + offset) for a in s.atoms)
        for b in s.bonds:
            target = np.add(ix, b.image_shift)
            other = int(np.ravel_multi_index(tuple(target % factors), dims))
            bonds.append(Bond(b.i + n * replica, b.j + n * other, b.order, tuple(target // factors), b.source, True))
    s.atoms = atoms
    s.bonds = bonds
    s.cell = Cell(cell.matrix * np.asarray(factors), cell.pbc)
    s.declared_net_charge *= copies
    s.metadata["supercell"] = {"factors": factors, "original_atoms": n, "order": "cell-major, z fastest"}
    s.add_warning(
        "PERIODIC_SUPERCELL",
        f"expanded periodic cell {dims}: {n} -> {s.natoms} atoms to distinguish bonded images",
        factors=factors,
    )
    s.validate()
