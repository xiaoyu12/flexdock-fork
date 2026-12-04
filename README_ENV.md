# Environment setup with `uv`

This replaces `build_env.sh` (conda). Dependencies live in `pyproject.toml`
and are pinned exactly in `uv.lock`, so the environment is reproducible.

## Quick start

```bash
uv sync                      # creates ./.venv and installs the docking/training deps
```

Optional extras:

```bash
uv sync --extra preprocess   # ESM embeddings + ESMFold (scripts/preprocess/*)
uv sync --extra eval         # posebusters (scripts/evaluate.py) -- see caveat below
uv sync --extra notebook     # jupyter + ipykernel
uv sync --all-extras         # everything
```

Run things without activating anything:

```bash
uv run python scripts/predict.py --help
uv run python scripts/train/train_config.py configs/example_config.yaml trainer.devices=2
```

Or activate the venv the usual way: `source .venv/bin/activate`.

`uv sync` is idempotent — re-run it after pulling to realign the venv with the
lockfile. To intentionally move a pin, edit `pyproject.toml` then `uv lock`.

## Verified on this machine

Python 3.11.15, torch 2.1.0+cu121, both RTX A6000s visible
(`torch.cuda.is_available() == True`, `device_count() == 2`, sm_86), and the
compiled `torch_scatter` / `torch_sparse` / `torch_cluster` extensions import
against torch 2.1.0. The full `scripts/predict.py`, `scripts/train/train.py`
and `scripts/train/train_config.py` import chains execute cleanly.

The cu121 build runs fine under the newer host driver (CUDA UMD 13.3) via
forward compatibility.

## Corrections made to `build_env.sh`

| Package | `build_env.sh` | Here | Why |
|---|---|---|---|
| `torchmetrics` | **missing** | `>=1.0,<2` | hard import in `flexdock/metrics/docking.py` and `models/pl_modules/inference.py` |
| `scikit-learn` | **missing** | latest | hard import in `models/pl_modules/filtering.py` |
| `joblib` | **missing** | latest | hard import in `data/modules/training/pipeline.py` |
| `ipykernel` | **missing** | `notebook` extra | `build_env.sh` called `python -m ipykernel install` without installing it |
| `numpy` | `==1.23.5` | `>=1.23.5,<2` | resolves to 1.26.4. torch 2.1.0 predates the NumPy 2 ABI break so `<2` is a hard ceiling, but nothing in this repo uses the aliases removed in 1.24 (`np.float`/`np.bool`/`np.int`), so the exact 1.23.5 floor was unnecessarily brittle against `scipy==1.15.1` and `rdkit==2024.3.6` |
| `torch-cluster` | unpinned | `==1.6.3+pt21cu121` | the flat index carries both 1.6.2 and 1.6.3; pin so the lock is deterministic |
| `ambertools` (conda) | installed | dropped | only supplied `pytraj` — see below |
| `prody` | `==2.4.1` | `>=2.4.1` → 2.6.1 | **2.4.1 has no cp311 wheel on PyPI**; moved to the `preprocess` extra since only `scripts/preprocess/extract_sequences_esmfold.py --use_prody` needs it |
| `fair-esm`, `posebusters`, `jupyter` | always | extras | not needed for docking inference or training |
| `sqlite==3.45.*` (conda) | installed | dropped | pip/uv use the interpreter's bundled sqlite3 |

Index routing is declared in `pyproject.toml` with two `explicit` uv indexes, so
only `torch` resolves from `download.pytorch.org/whl/cu121` and only the three
compiled extensions resolve from the PyG flat index; everything else comes from
PyPI.

## `pytraj` is optional (affects PoseBusters checks only)

`pytraj` ships with AmberTools and publishes no wheel for Python 3.11 (PyPI has
cp35–cp38 only; the sdist needs `libcpptraj`), so it is **not** installed in
this venv.

`flexdock/metrics/posebusters.py` used to import it at module level, which made
`scripts/evaluate.py` unimportable without AmberTools. That import is now lazy
(along with the `PoseBusters` import and its `buster` singleton), so
`evaluate.py` runs and computes every non-PoseBusters metric — RMSDs, centroid
and rotation magnitudes, timings — without it.

Only `bust()` needs it. Calling it without `pytraj` raises a specific
`ImportError` naming the conda install, deliberately raised *outside* the
function's `except Exception` block so it cannot be swallowed into the
`return None` that downstream code reads as a merely-failed pose.

To get the full PoseBusters validity checks, supply `pytraj` from conda:

```bash
conda install -c conda-forge ambertools      # into the active env, or:
conda create -n flexdock-eval -c conda-forge python=3.10 ambertools posebusters
```

## Gotcha: SO(3)/torus caches are written to the current working directory

On first import, `flexdock/geometry/manifolds/{so3,torus}.py` precompute
truncated series and cache them as hidden files **relative to `os.getcwd()`**:
`.so3_*.npy` (~32 MB) and `.torus_p.npy` + `.torus_score.npy` (~400 MB).

**Run from the repo root.** Every other working directory pays the
precomputation again — about 6 minutes for SO(3) plus a few more for the torus —
and another ~430 MB of disk.

Cache reads and writes are now handled by `flexdock/geometry/manifolds/cache.py`,
which makes them interrupt-safe: a set is used only when *every* file in it
loads, and each file is written to a temporary name and `os.replace`-d into
position. Previously `torus.py` guarded on `.torus_p.npy` alone and then also
loaded `.torus_score.npy` (and `so3.py` guarded one file out of four), so a
process killed between two `np.save` calls left a cache that poisoned every
later import with `FileNotFoundError`. That now simply recomputes. The same
guard covers truncated or corrupt files, and concurrent writers such as racing
DDP ranks can no longer tear each other's output.

If you are on an older checkout and hit that `FileNotFoundError`, clear the
caches and re-run:

```bash
rm -f .torus_p.npy .torus_score.npy .so3_*.npy
```

A benign `RuntimeWarning: invalid value encountered in divide` from `torus.py`
during precompute is expected (underflow in the distribution tails).

## Still required before you can actually run inference

The venv is only the software half. You also need:

1. **Model weights** — Google Drive link in `README.md`, extracted to
   `flexdock_models/{docking,filtering,relaxation}`.
2. **Precomputed ESM embeddings** for your targets (`--esm_embeddings_path`).
3. **Input CSV** with `apo_rec_path`, `holo_path`, `base_dir`, ligand columns
   and explicit `pocket_residues` — see `examples/inference_pdbbind_5.csv`.
4. For training: the processed PDBBind complexes (Google Drive, tens of GB).

Note that `README.md` references `default_inference_args.yaml` and
`configs/example_config.yaml`, neither of which exists in this repo; inference
defaults come from the argparse block in `scripts/predict.py`.

## Disk

`.venv` is ~6.1 GB (torch + cu121 runtime libraries dominate). It is already
covered by `.gitignore`. `uv.lock` **should** be committed.
