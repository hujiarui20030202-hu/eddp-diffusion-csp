"""MVP Demo 1: Verify airsspy (SeedAtoms), PyXtal random crystal generation, and MACE-MP-0 relaxation on Apple Silicon."""

import shutil
import time
import warnings

import numpy as np
import torch
from ase.build import bulk
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")


def test_airsspy():
    print("\n=== 1. airsspy Check ===")
    import airsspy

    buildcell_path = shutil.which("buildcell")
    print(f"airsspy imported from: {airsspy.__file__}")
    print(f"External 'buildcell' binary in PATH: {buildcell_path}")

    seed = airsspy.SeedAtoms("Ti2O4")
    seed.gentags.symmops = (2, 4)
    seed.gentags.minsep = 1.5
    cell_text = seed.get_cell_inp_lines()
    print(f"airsspy SeedAtoms generated .cell spec ({len(cell_text)} lines), sample:")
    for line in cell_text[:6]:
        print("  ", line.rstrip())

    if buildcell_path:
        t0 = time.perf_counter()
        atoms = seed.build_random_atoms()
        print(f"airsspy build_random_atoms() succeeded in {time.perf_counter() - t0:.3f}s -> {atoms.get_chemical_formula()}")
        return atoms
    else:
        print("-> NOTE: airsspy works for .cell generation, but build_random_atoms() requires compiling AIRSS 'buildcell' (Fortran).")
        return None


def test_pyxtal():
    print("\n=== 2. PyXtal Pure-Python Random Crystal Check ===")
    from pyxtal import pyxtal

    t0 = time.perf_counter()
    c = pyxtal()
    # Generate a random TiO2 crystal with Z=2 (Ti2O4) in a random tetragonal/orthorhombic space group (e.g. SG 136 or 62)
    c.from_random(3, 136, ["Ti", "O"], [2, 4])
    atoms = c.to_ase()
    dt = time.perf_counter() - t0
    sga = SpacegroupAnalyzer(AseAtomsAdaptor.get_structure(atoms), symprec=0.1)
    print(
        f"PyXtal generated random {atoms.get_chemical_formula()} ({len(atoms)} atoms) "
        f"in {dt:.3f}s | SG={sga.get_space_group_symbol()} ({sga.get_space_group_number()})"
    )
    return atoms


def test_mace(random_atoms):
    print("\n=== 3. MACE-MP-0 (small) Energy & Relaxation Check ===")
    from mace.calculators import mace_mp

    print(f"PyTorch {torch.__version__} | MPS built={torch.backends.mps.is_built()} | MPS available={torch.backends.mps.is_available()}")

    # Benchmark CPU float64 (always exact, best for small-cell relaxation)
    t0 = time.perf_counter()
    calc_cpu = mace_mp(model="small", device="cpu", default_dtype="float64")
    load_dt = time.perf_counter() - t0
    print(f"Loaded MACE-MP-0 (small, CPU float64) in {load_dt:.2f}s")

    # Quick single-point on Diamond Si
    si = bulk("Si", "diamond", a=5.43)
    si.calc = calc_cpu
    t0 = time.perf_counter()
    e_si = si.get_potential_energy()
    f_si = si.get_forces()
    print(f"Si diamond single-point (CPU float64): E={e_si/len(si):.4f} eV/atom, max|F|={np.abs(f_si).max():.4e} eV/A ({(time.perf_counter()-t0)*1e3:.1f} ms)")

    # Relax random Ti2O4 structure using CPU float64
    atoms = random_atoms.copy()
    atoms.calc = calc_cpu
    e_init = atoms.get_potential_energy() / len(atoms)
    t0 = time.perf_counter()
    opt = BFGS(FrechetCellFilter(atoms), logfile=None)
    opt.run(fmax=0.05, steps=60)
    dt_rel = time.perf_counter() - t0
    e_final = atoms.get_potential_energy() / len(atoms)
    sga = SpacegroupAnalyzer(AseAtomsAdaptor.get_structure(atoms), symprec=0.1)
    print(
        f"Random Ti2O4 relaxation (CPU float64, {opt.nsteps} steps in {dt_rel:.2f}s): "
        f"E: {e_init:.4f} -> {e_final:.4f} eV/atom | SG={sga.get_space_group_symbol()} ({sga.get_space_group_number()})"
    )

    # Also test MPS float32 if available (demonstrating the torch.load map_location='mps' float64 pitfall)
    if torch.backends.mps.is_available():
        try:
            _ = mace_mp(model="small", device="mps", default_dtype="float32")
            print("Direct mace_mp(device='mps', default_dtype='float32') succeeded.")
        except TypeError as e:
            print(f"Direct mace_mp(device='mps') failed as expected on float64 checkpoint: {e}")
            # Workaround: load on CPU, cast model to float32, then move to MPS
            calc_mps = mace_mp(model="small", device="cpu", default_dtype="float32")
            calc_mps.device = torch.device("mps")
            calc_mps.models = [m.float().to("mps") for m in calc_mps.models]
            si_mps = bulk("Si", "diamond", a=5.43)
            si_mps.calc = calc_mps
            _ = si_mps.get_potential_energy()  # warmup
            t0 = time.perf_counter()
            e_mps = si_mps.get_potential_energy()
            dt_mps = (time.perf_counter() - t0) * 1e3
            print(f"Workaround CPU->float32->MPS Si single-point: E={e_mps/len(si_mps):.4f} eV/atom ({dt_mps:.1f} ms)")
    else:
        print("MPS not available in current process (expected if running inside macOS sandbox; works natively in terminal).")


if __name__ == "__main__":
    a_airss = test_airsspy()
    a_pyxtal = test_pyxtal()
    test_mace(a_airss if a_airss is not None else a_pyxtal)
