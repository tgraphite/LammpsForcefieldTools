"""UFF data from the installed Open Babel wheel and local harmonic approximations.

Bond and angle k follow LAMMPS real units (no 1/2 in the potential).
The torsion barrier is shared among paths about one central bond.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ..domain.structure import Structure
from ..errors import ParameterError


@dataclass(frozen=True)
class Site:
    name: str
    radius: float
    angle: float
    diameter: float
    epsilon: float
    z: float
    barrier: float
    u: float
    chi: float


@lru_cache(maxsize=1)
def sites() -> dict[str, Site]:
    import openbabel

    files = sorted(Path(openbabel.__file__).parent.glob("share/openbabel/*/UFF.prm"))
    if not files:
        raise ParameterError("Open Babel UFF.prm missing", hint="install openbabel-wheel")
    table = {}
    for line in files[-1].read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] != "param" or fields[1] in {"D", "Du"}:
            continue
        name = fields[1]
        site = Site(name, *(float(fields[i]) for i in (2, 3, 4, 5, 7, 8, 9, 10)))
        table[name] = site
        table.setdefault(re.match("[A-Z][a-z]?", name)[0], site)
    table["Lr"] = table["Lw"]
    return table


class Environment:
    def __init__(self, structure: Structure):
        self.neighbors = {a.index: {} for a in structure.atoms}
        for b in structure.bonds:
            self.neighbors[b.i][b.j] = self.neighbors[b.j][b.i] = b.order
        self.sites = {}
        table = sites()
        for a in structure.atoms:
            links = self.neighbors[a.index]
            e = a.element
            order = max(links.values(), default=1)
            key = e
            if e in {"C", "O", "N"}:
                suffix = "1" if order >= 2.5 else "2" if order >= 1.8 else "R" if order >= 1.4 else "3"
                key = e + "_" + suffix
                if e == "O" and len(links) == 2 and all(structure.atom(i).element == "Si" for i in links):
                    key = "O_3_z"
            elif e == "Fe" and len(links) == 6:
                key = "Fe6+2"
            elif e == "S" and len(links) >= 4:
                key = "S_3+6"
            elif e == "B" and len(links) == 3:
                key = "B_2"
            if key not in table:
                raise ParameterError(f"no UFF site for element {e} at atom {a.index}")
            self.sites[a.index] = table[key]

    def bond(self, i: int, j: int) -> tuple[float, float]:
        a, b = self.sites[i], self.sites[j]
        r = (a.radius + b.radius) * (1 - 0.1332 * math.log(self.neighbors[i][j]))
        r -= a.radius * b.radius * (math.sqrt(a.chi) - math.sqrt(b.chi)) ** 2 / (a.chi * a.radius + b.chi * b.radius)
        return r, 332.06 * a.z * b.z / r**3

    def angle(self, indices: tuple[int, ...], observed: float) -> tuple[float, float]:
        i, j, k = indices
        center = self.sites[j]
        theta = center.angle
        # For bridged halides and polyhedra with several distinct angles a
        # single ideal angle would collapse the supplied coordination shell.
        if len(self.neighbors[j]) > 4 or center.name in {"Cl", "F_", "Br", "I_"}:
            theta = observed
        x, _ = self.bond(i, j)
        y, _ = self.bond(j, k)
        cos = math.cos(math.radians(theta))
        d2 = x * x + y * y - 2 * x * y * cos
        if d2 < 1e-6:
            raise ParameterError(f"degenerate angle at atoms {indices}")
        curvature = 332.06 * self.sites[i].z * self.sites[k].z * (3 * x * y * (1 - cos * cos) - d2 * cos) / d2**2.5
        return theta, max(1.0, curvature)

    def torsion(self, indices: tuple[int, ...]) -> tuple[float, int, float]:
        _, j, k, _ = indices
        a, b = self.sites[j], self.sites[k]
        order = self.neighbors[j][k]
        paths = max(1, (len(self.neighbors[j]) - 1) * (len(self.neighbors[k]) - 1))
        planar = sum(s.name.endswith(("_2", "_R")) for s in (a, b))
        if planar == 2 and a.u * b.u > 0:
            return 2.5 * math.sqrt(a.u * b.u) * (1 + 4.18 * math.log(order)) / paths, 2, 180.0
        if planar == 1:
            return 0.5 / paths, 6, 180.0
        if a.barrier * b.barrier > 0:
            return 0.5 * math.sqrt(a.barrier * b.barrier) / paths, 3, 0.0
        # Weak rotational restraint for unclassified coordination environments.
        return 0.1 / paths, 3, 0.0
