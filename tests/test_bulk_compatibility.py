"""Regression tests for the public 1.3 periodic and missing-parameter contracts."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from lft.cli import main
from lft.config import PipelineConfig
from lft.domain.structure import Atom, Cell, Structure
from lft.domain.topology import Bond
from lft.errors import ChargeError, InputError, ValidationError
from lft.forcefields.matching import assign_force_field
from lft.io.loaders import load_structure
from lft.parameterize.classic import parameterize
from lft.pipeline import run_pipeline
from lft.topology import compute_winding, enumerate_terms, infer_bonds
from scripts.gt44_sobtop_compare import compare_itp

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    "name,element,count,rank,cross,torsions",
    [
        ("diamond_3x3x3", "C", 216, 3, 99, 3888),
        ("SiO2_3x3x3", "Si", 108, 3, 54, 1296),
        ("opted_5x5x1", "Fe", 25, 2, 28, 1200),
    ],
)
def test_bulk(name, element, count, rank, cross, torsions):
    s = load_structure(FIXTURES / "crystals" / f"{name}.pdb")
    infer_bonds(s)
    enumerate_terms(s)
    assert compute_winding(s)["rank"] == rank
    assert sum(any(b.image_shift) for b in s.bonds) == cross
    params = parameterize(s, assign_force_field(s, "gaff+uff"))
    types = [a.atom_type for a in s.atoms if a.element == element]
    assert len(types) == count
    assert set(types) == ({"c3"} if element == "C" else {"UF_" + element})
    assert len(params.dihedral_parameters) == len(s.dihedrals) == torsions
    assert all(v.k > 0 for v in params.bond_parameters + params.angle_parameters)
    assert all(np.isfinite(v.k) for v in params.dihedral_parameters)


def test_uff_model_goes_beyond_initial_geometry():
    s = Structure("stretched", [Atom(1, "C", "C1", [0, 0, 0]), Atom(2, "C", "C2", [8, 0, 0])], [Bond(1, 2)])
    p = parameterize(s, assign_force_field(s, "uff"))
    bond = p.bond_parameters[0]
    assert bond.r0 == pytest.approx(1.514)
    assert bond.k == pytest.approx(332.06 * 1.912**2 / 1.514**3)
    assert bond.source == "uff:bond"


def test_manual_override_beats_library():
    s = load_structure(FIXTURES / "validation/molecules/ethanol.mol2")
    enumerate_terms(s)
    p = assign_force_field(s, "gaff")
    p.metadata["manual_parameters"] = {"bonds": {"c3-c3": {"r0": 1.56, "k": 321}}}
    parameterize(s, p)
    assert any(b.source == "manual" and b.k == 321 for b in p.bond_parameters)


@pytest.mark.parametrize("policy", ["complete", "strict", "permissive"])
def test_cli_policy(tmp_path, policy, capsys):
    path = tmp_path / "chain.xyz"
    path.write_text("4\nchain\nC 0 0 0 0\nC 1.5 0 0 0\nC 2 1.4 0 0\nC 3 1.4 1 0\n")
    args = ["-f", str(path), "--ff", "uff", "--outdir", str(tmp_path), "--lammpsdata"]
    rc = main(args + ([] if policy == "complete" else ["--parameter-policy", policy]))
    output = tmp_path / "chain.data"
    err = capsys.readouterr().err
    if policy == "strict":
        assert rc == 2 and "strict" in err and not output.exists()
    else:
        assert rc == 0 and "PARAMETER_GENERIC_GUESS" in err
        assert ("1 dihedrals" if policy == "complete" else "0 dihedrals") in output.read_text()


def test_cli_conflict(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["-f", "unused", "--parameter-policy", "strict", "--allow-missing-torsions"])
    assert exc.value.code == 2
    assert "conflicts" in capsys.readouterr().err


def _primitive(tmp_path, links):
    path = tmp_path / "chain.json"
    path.write_text(
        json.dumps(
            {
                "cell": {"lengths_angles": [1.5, 20, 20]},
                "atoms": [{"element": "C", "position_angstrom": [0, 1, 1]}],
                "bonds": links,
            }
        )
    )
    return path


@pytest.mark.parametrize("explicit", [False, True])
def test_self_image_auto_expansion_and_charge_mapping(tmp_path, explicit):
    path = _primitive(tmp_path, [{"i": 1, "j": 1, "image_shift": [1, 0, 0]}] if explicit else [])
    q = tmp_path / "q.txt"
    q.write_text("0.0\n")
    result = run_pipeline(PipelineConfig(path, charge=str(q), outdir=tmp_path, lammps_data=True, emit_lt=False))
    s = result.structure
    assert s.natoms == len(s.bonds) == len(s.angles) == len(s.pairs) == 7
    assert compute_winding(s)["rank"] == 1
    assert all(a.charge_source == "input" for a in s.atoms)
    assert not s.dihedrals
    assert "pppm" not in result.artifacts["input"].read_text()
    image = json.loads(result.artifacts["image_map"].read_text())
    assert image["supercell"]["factors"] == [7, 1, 1]
    enumerate_terms(s)
    assert s.natoms == 7


def test_multiedge_two_site_chain():
    s = Structure(
        "chain",
        [Atom(1, "C", "C1", [0, 1, 1]), Atom(2, "C", "C2", [1.5, 1, 1])],
        [Bond(1, 2, shift_explicit=True), Bond(1, 2, image_shift=(-1, 0, 0))],
        Cell.from_parameters(3, 12, 12),
    )
    infer_bonds(s)
    enumerate_terms(s)
    assert len(s.bonds) == s.natoms == 8
    assert len(s.pairs) == 8
    assert len({(b.i, b.j) for b in s.bonds}) == 8
    assert all(
        np.linalg.norm(s.atom(b.j).position + s.cell.image_vector(b.image_shift) - s.atom(b.i).position)
        == pytest.approx(1.5)
        for b in s.bonds
    )


def test_periodic_charges_must_be_explicit(tmp_path):
    path = _primitive(tmp_path, [])
    with pytest.raises(ChargeError):
        run_pipeline(PipelineConfig(path, outdir=tmp_path))


@pytest.mark.parametrize("shift", [[0, 0, 0], [0, 0, 1.5], [1, 2]])
def test_invalid_self_bond(tmp_path, shift):
    with pytest.raises((ValidationError, InputError)):
        load_structure(_primitive(tmp_path, [{"i": 1, "j": 1, "image_shift": shift}]))


def test_triclinic_skew_wrap_and_partial_boundary():
    cell = Cell.from_parameters(12, 13, 14, 90, 90, 110, pbc=(True, True, False))
    s = Structure(
        "wrap",
        [
            Atom(1, "C", "A", cell.cartesian([2, 0, 0])),
            Atom(2, "C", "B", cell.cartesian([0, 0.9, 0])),
            Atom(3, "C", "C", cell.cartesian([0, 0, 0.9])),
        ],
        cell=cell,
    )
    infer_bonds(s)
    assert [b.key for b in s.bonds] == [(1, 2, (2, -1, 0))]


def test_sobtop_mutations():
    ref = {
        "atoms": {1: "c3", 2: "c3"},
        "atomtypes": {"c3": {"sigma_nm": 0.34, "eps_kj": 0.1}},
        "bonds": [(1, 2, 0.15, 100)],
        "angles": [],
        "pairs": set(),
        "impropers": [],
        "dihedrals": [(1, 2, 3, 4, 9, 180, 3, 1), (1, 2, 3, 4, 9, 180, 1, 2)],
    }
    ours = deepcopy(ref)
    ours["dihedrals"].reverse()
    assert compare_itp(ours, ref)["pass"]
    for key in ("bonds", "dihedrals", "atomtypes", "atoms"):
        bad = deepcopy(ours)
        bad[key].clear()
        assert not compare_itp(bad, ref)["pass"]


def test_single_long_one_four_path_needs_expansion():
    s = Structure("silicon", [Atom(i+1, "Si", "Si", [1+2.3*i,1+0.3*(i%2),1]) for i in range(4)],cell=Cell.from_parameters(11.4,25,25))
    infer_bonds(s)
    enumerate_terms(s)
    assert s.metadata["supercell"]["factors"]==[2,1,1]
    assert len(s.bonds)==6 and len(s.pairs)==2


def test_rotated_periodic_cell(tmp_path):
    source=tmp_path/"rotated.json"
    source.write_text(json.dumps({"cell":{"matrix_angstrom":[[0,-16,0],[15,0,0],[0,0,17]]},"atoms":[{"element":"C","position_angstrom":[-3,2,4],"charge":0}]}))
    s=run_pipeline(PipelineConfig(source,outdir=tmp_path,force_field="uff")).structure
    np.testing.assert_allclose(s.cell.matrix,np.diag([15,16,17]))
    np.testing.assert_allclose(s.atom(1).position,[2,3,4])


def test_graphene_primitive_cell_multiple_periodic_bonds():
    cell = Cell.from_parameters(2.46, 2.46, 20, 90, 90, 120)
    s = Structure('graphene', [Atom(1, 'C', 'C1', cell.cartesian([0, 0, 0])), Atom(2, 'C', 'C2', cell.cartesian([1/3, 2/3, 0]))], cell=cell)
    infer_bonds(s)
    assert len(s.bonds) == 3
    enumerate_terms(s)
    assert (s.natoms, len(s.bonds)) == (50, 75)
    assert all(sum(b.i == a.index or b.j == a.index for b in s.bonds) == 3 for a in s.atoms)


def test_compare_rejects_nan():
    ref = {'atoms': {1:'c', 2:'c'}, 'atomtypes': {'c': {'sigma_nm': 0.3, 'eps_kj': 0.2}}, 'bonds': [(1,2,0.15,100.)], 'angles': [], 'dihedrals': [], 'impropers': [], 'pairs': set()}
    bad = deepcopy(ref)
    bad['bonds'] = [(1,2,float('nan'),100.)]
    assert not compare_itp(bad,ref)['pass']
    bad = deepcopy(ref)
    bad['atomtypes']['c']['sigma_nm'] = float('nan')
    assert not compare_itp(bad,ref)['pass']


def test_winding_multiedge_before_expansion():
    cell = Cell.from_parameters(3,12,12)
    s = Structure('chain', [Atom(1,'C','C1',[0,0,0]), Atom(2,'C','C2',[1.5,0,0])], [Bond(1,2,shift_explicit=True), Bond(1,2,image_shift=(-1,0,0))], cell)
    assert compute_winding(s)['rank'] == 1


def test_periodic_cutoff_respects_skew_face_height():
    cell = Cell.from_parameters(20, 20, 30, 90, 90, 30)
    assert cell.cutoff_angstrom() == pytest.approx(4.9)
