from copy import deepcopy
import os

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Geometry import Point3D
from tempfile import TemporaryDirectory

# pytraj ships with AmberTools and has no wheel for Python 3.11, and PoseBusters
# is an optional extra. Both are imported lazily so that merely importing this
# module -- which flexdock.metrics.evaluator does unconditionally -- does not
# require either. Only bust() itself needs them.

_BUSTER = None


def _get_pytraj():
    try:
        import pytraj as pt
    except ImportError as exc:
        raise ImportError(
            "pytraj is required to build the conditioning receptor for "
            "PoseBusters checks, but it is not installed. It ships with "
            "AmberTools and is not pip-installable on Python 3.11; install it "
            "with `conda install -c conda-forge ambertools`. Metrics that do "
            "not call bust() work without it."
        ) from exc
    return pt


def _get_buster():
    global _BUSTER
    if _BUSTER is None:
        try:
            from posebusters import PoseBusters
        except ImportError as exc:
            raise ImportError(
                "posebusters is required for bust(). Install the optional "
                "extra with `uv sync --extra eval`."
            ) from exc
        _BUSTER = PoseBusters("dock")
    return _BUSTER


def add_conformer(mol, coords, add_hs: bool = False):
    if add_hs:
        # Hydrogens are needed to get good structures, and prevent chirality issues
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDG()
    params.useRandomCoords = True
    cid = AllChem.EmbedMolecule(mol, params)
    mol = Chem.RemoveHs(mol)
    conf = mol.GetConformer(cid)
    for atom_idx in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(atom_idx, Point3D(*coords[atom_idx].tolist()))
    return mol


def bust(input_dict):
    # Resolved outside the try block on purpose: a missing dependency is a
    # setup error and must surface, not get swallowed into a `return None`
    # that downstream code mistakes for a failed-but-expected pose.
    pt = _get_pytraj()
    buster = _get_buster()

    try:
        # TODO: uncomment this later if possible
        # avg_energy_df = pd.read_csv("test_avg_energies.csv").set_index("pdb_id")

        pred_mol = deepcopy(input_dict["mol"])
        pred_mol.RemoveAllConformers()
        filterHs = input_dict["filterHs"]
        pred_mol = add_conformer(
            pred_mol,
            input_dict["lig_pred"][
                filterHs
            ],  # Typically for SDF files, Hs are at the end
            add_hs=input_dict["add_hs"],
        )

        # conf_energy = get_conf_energy(pred_mol, conf_id=0)
        # avg_energy = avg_energy_df.loc[input_dict['pdb_id']]['avg_energy']
        # energy_check = (conf_energy / avg_energy) <= 100

        with TemporaryDirectory() as tmp_dir:
            mol_cond_path = os.path.join(
                tmp_dir, f'{input_dict["pdb_id"]}_cond_protein.pdb'
            )
            apo_traj = pt.load(input_dict["apo_rec_path"])
            full_atom_pred = apo_traj.xyz
            full_atom_pred[
                :, pt.select(input_dict["pocket_mask"], apo_traj.topology)
            ] = input_dict["atom_pred"]
            pred_traj = pt.Trajectory(xyz=full_atom_pred, top=apo_traj.topology)
            pt.write_traj(mol_cond_path, pred_traj, overwrite=True)

            bust_df = buster.bust(mol_pred=pred_mol, mol_cond=mol_cond_path)

            bust_df["pb_valid"] = bust_df.all(axis=1)

        for key in [
            "pdb_id",
            "time",
            "success",
            "lig_rmsds",
            "lig_centered_rmsds",
            "lig_aligned_rmsds",
            "lig_tr_mags",
            "lig_rot_mags",
            "aa_rmsds",
            "bb_rmsds",
            "lig_scrmsds",
        ]:
            bust_df[key] = input_dict[key]
        return bust_df.set_index("pdb_id")

    except Exception as e:
        print(f"Failed bust due to {e}")
        return None
