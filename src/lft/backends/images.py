"""Stream periodic diagnostics without allocating a second copy of the graph."""

from __future__ import annotations

import json
from pathlib import Path

from ..domain.structure import Structure
from ..domain.topology import LiftedTerm
from ..topology.pbc import compute_winding


def write_image_map(structure: Structure, path: Path, backend: str) -> None:
    def payload(term: LiftedTerm) -> dict:
        positions = []
        for index, image in zip(term.atoms, term.atom_images):
            point = structure.atom(index).position
            if structure.cell:
                point = point + structure.cell.image_vector(image)
            positions.append(point.tolist())
        return {"atoms": term.atoms, "atom_images": term.atom_images, "local_positions_angstrom": positions}

    header = {
        "schema": "lft.image_map.v1",
        "backend": backend,
        "cell": structure.cell.to_dict() if structure.cell else None,
        "supercell": structure.metadata.get("supercell"),
        "winding": compute_winding(structure),
    }
    with path.open("w") as out:
        out.write(json.dumps(header, sort_keys=True)[:-1])
        for key in ("bonds", "angles", "dihedrals", "impropers", "pairs"):
            out.write(f',\n"{key}":[')
            for count, term in enumerate(getattr(structure, key)):
                if count:
                    out.write(",\n")
                record = (
                    {"atoms": [term.i, term.j], "image_shift": term.image_shift, "order": term.order}
                    if key == "bonds"
                    else payload(term)
                )
                out.write(json.dumps(record, separators=(",", ":")))
            out.write("]")
        out.write("}\n")
