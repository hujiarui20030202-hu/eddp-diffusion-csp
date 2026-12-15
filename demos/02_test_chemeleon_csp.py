"""MVP Demo 2: Run Chemeleon-DNG (Diffusion CSP) on Apple Silicon M3 and score with MACE-MP-0."""

import os
import time
import warnings
from pathlib import Path

import torch
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)


def run_chemeleon_csp(formula="Ti2O4", num_samples=5):
    from chemeleon_dng.sample import sample
    from mace.calculators import mace_mp

    out_dir = PROJECT_ROOT / "results" / "chemeleon_mvp"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Try MPS first if available, else CPU
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"=== Chemeleon-DNG CSP MVP ({formula}, N={num_samples}) ===")
    print(f"Target device: {device}")

    t0 = time.perf_counter()
    try:
        gen_atoms = sample(
            task="csp",
            formulas=formula,
            num_samples=num_samples,
            batch_size=num_samples,
            output_dir=str(out_dir),
            device=device,
            save_json=True,
            return_structures=False,
        )
        used_device = device
    except Exception as e:
        print(f"MPS failed ({type(e).__name__}: {e}); falling back to CPU...")
        t0 = time.perf_counter()
        gen_atoms = sample(
            task="csp",
            formulas=formula,
            num_samples=num_samples,
            batch_size=num_samples,
            output_dir=str(out_dir),
            device="cpu",
            save_json=True,
            return_structures=False,
        )
        used_device = "cpu"

    dt_gen = time.perf_counter() - t0
    print(f"Generated {len(gen_atoms)} structures on {used_device} in {dt_gen:.2f}s ({dt_gen/len(gen_atoms):.2f}s/struct)")

    # Evaluate Raw vs MACE-MP-0 Relaxed
    calc = mace_mp(model="small", device="cpu", default_dtype="float64")
    print("\nSample | Raw E (eV/at) | Raw SG (0.1 / 0.01) | Relaxed E (eV/at) | Relaxed SG (0.1 / 0.01) | Steps")
    print("-" * 102)
    for idx, atoms in enumerate(gen_atoms):
        a_raw = atoms.copy()
        a_raw.calc = calc
        e_raw = a_raw.get_potential_energy() / len(a_raw)
        s_raw = AseAtomsAdaptor.get_structure(a_raw)
        sg_raw_01 = SpacegroupAnalyzer(s_raw, symprec=0.1).get_space_group_symbol()
        sg_raw_001 = SpacegroupAnalyzer(s_raw, symprec=0.01).get_space_group_symbol()

        a_rel = atoms.copy()
        a_rel.calc = calc
        opt = BFGS(FrechetCellFilter(a_rel), logfile=None)
        opt.run(fmax=0.05, steps=60)
        e_rel = a_rel.get_potential_energy() / len(a_rel)
        s_rel = AseAtomsAdaptor.get_structure(a_rel)
        sg_rel_01 = SpacegroupAnalyzer(s_rel, symprec=0.1).get_space_group_symbol()
        sg_rel_001 = SpacegroupAnalyzer(s_rel, symprec=0.01).get_space_group_symbol()

        print(
            f"  #{idx:2d}  | {e_raw:13.4f} | {sg_raw_01:>8s} / {sg_raw_001:<8s} | "
            f"{e_rel:17.4f} | {sg_rel_01:>8s} / {sg_rel_001:<8s} | {opt.nsteps:4d}"
        )


if __name__ == "__main__":
    run_chemeleon_csp("Ti2O4", num_samples=5)
