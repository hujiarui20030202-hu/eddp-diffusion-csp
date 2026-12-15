"""MVP Demo 3: End-to-End Closed-Loop Benchmark on Apple Silicon M3 (16GB, Python 3.12).

Compares 3 methods on Ti2O4 at:
  Case A: Ambient pressure (P = 0 GPa, in-distribution for diffusion models)
  Case B: High pressure (P = 80 GPa, H = E + PV, out-of-distribution for 0-GPa diffusion models)

Methods:
  1. Direct Random Search (PyXtal) + MACE-MP-0 (Oracle baseline)
  2. Random Search (PyXtal) + On-the-fly EDDP (Pickard 2022 PyTorch/NNLS) -> top-k Oracle verification
  3. Diffusion Model (Chemeleon-DNG CSP on M3 MPS) -> Raw vs Oracle-relaxed
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS
from ase.units import GPa
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.eddp_torch import EDDPCalculator, EDDPConfig, EDDPEnsemble


def generate_random_ti2o4(n: int, seed: int = 0, volume_scale: float = 1.0) -> list[Atoms]:
    """Generate symmetric random Ti2O4 cells using PyXtal (pure-Python AIRSS analogue)."""
    from pyxtal import pyxtal

    rng = np.random.default_rng(seed)
    # Mix of common space groups spanning triclinic -> tetragonal -> orthorhombic -> monoclinic
    sg_pool = [1, 2, 11, 12, 14, 15, 58, 60, 62, 63, 136, 139, 141]
    structures: list[Atoms] = []
    attempts = 0
    while len(structures) < n and attempts < n * 20:
        attempts += 1
        sg = int(rng.choice(sg_pool))
        c = pyxtal()
        try:
            c.from_random(3, sg, ["Ti", "O"], [2, 4], factor=volume_scale)
            if c.valid:
                structures.append(c.to_ase())
        except Exception:
            continue
    return structures


def min_interatomic_distance(atoms: Atoms) -> float:
    """Return shortest periodic interatomic distance in Angstrom."""
    from ase.neighborlist import primitive_neighbor_list

    d = primitive_neighbor_list("d", pbc=atoms.pbc, cell=atoms.cell.array, positions=atoms.positions, cutoff=3.0)
    return float(d.min()) if len(d) > 0 else 3.0


def is_physically_valid(atoms: Atoms, d_min_cut: float = 1.15) -> bool:
    vol_per_atom = abs(atoms.get_volume()) / len(atoms)
    if not (5.0 <= vol_per_atom <= 45.0):
        return False
    return min_interatomic_distance(atoms) >= d_min_cut


def relax_with_pressure(
    atoms: Atoms, calc, pressure_gpa: float = 0.0, fmax: float = 0.05, steps: int = 50, maxstep: float = 0.08
):
    """Variable-cell relaxation minimizing H = E + P*V with physical validity checks."""
    a = atoms.copy()
    a.calc = calc
    p_ev_a3 = pressure_gpa * GPa
    try:
        ecf = FrechetCellFilter(a, scalar_pressure=p_ev_a3)
        opt = BFGS(ecf, logfile=None, maxstep=maxstep)
        opt.run(fmax=fmax, steps=steps)
        if not is_physically_valid(a):
            return a, float("inf"), opt.nsteps, False
        e_tot = a.get_potential_energy()
        vol = abs(a.get_volume())
        h_per_atom = (e_tot + p_ev_a3 * vol) / len(a)
        if not (-12.0 <= h_per_atom <= 5.0):
            return a, float("inf"), opt.nsteps, False
        return a, h_per_atom, opt.nsteps, True
    except Exception:
        return a, float("inf"), 0, False


def enthalpy_per_atom(atoms: Atoms, calc, pressure_gpa: float = 0.0) -> float:
    a = atoms.copy()
    a.calc = calc
    p_ev_a3 = pressure_gpa * GPa
    return (a.get_potential_energy() + p_ev_a3 * abs(a.get_volume())) / len(a)


def count_unique_low_energy(results: list[tuple[Atoms, float]], window_ev: float = 0.10) -> tuple[int, float]:
    valid = [(a, h) for a, h in results if np.isfinite(h)]
    if not valid:
        return 0, float("inf")
    h_min = min(h for _, h in valid)
    low = [(a, h) for a, h in valid if h <= h_min + window_ev]
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0)
    unique_structs = []
    for a, _ in sorted(low, key=lambda x: x[1]):
        s = AseAtomsAdaptor.get_structure(a)
        if not any(matcher.fit(s, u) for u in unique_structs):
            unique_structs.append(s)
    return len(unique_structs), h_min


def spacegroup_pair(atoms: Atoms) -> str:
    s = AseAtomsAdaptor.get_structure(atoms)
    s01 = SpacegroupAnalyzer(s, symprec=0.1).get_space_group_symbol()
    s001 = SpacegroupAnalyzer(s, symprec=0.01).get_space_group_symbol()
    return f"{s01} / {s001}"


def build_ephemeral_eddp(oracle_calc, pressure_gpa: float, n_seed_structs: int = 20, seed: int = 42):
    """Build an on-the-fly EDDP from small random + rattled structures evaluated at target pressure regime."""
    vol_scale = 0.85 if pressure_gpa >= 20.0 else 1.0
    seeds = generate_random_ti2o4(n_seed_structs, seed=seed, volume_scale=vol_scale)
    rng = np.random.default_rng(seed + 1)

    train_atoms: list[Atoms] = []
    train_energies: list[float] = []
    t0 = time.perf_counter()

    for s in seeds:
        # Short relaxation trajectory snapshot + rattled/strained distortions (ephemeral data)
        rel_a, _, _, ok = relax_with_pressure(s, oracle_calc, pressure_gpa=pressure_gpa, fmax=0.15, steps=15)
        if not ok:
            continue
        for variant_idx in range(4):
            v = rel_a.copy()
            if variant_idx == 1:
                v.rattle(stdev=0.06, seed=int(rng.integers(1, 10000)))
            elif variant_idx == 2:
                scale = float(rng.uniform(0.94, 1.06))
                v.set_cell(v.cell * scale, scale_atoms=True)
                v.rattle(stdev=0.04, seed=int(rng.integers(1, 10000)))
            elif variant_idx == 3:
                scale = float(rng.uniform(0.90, 0.96))
                v.set_cell(v.cell * scale, scale_atoms=True)
            if not is_physically_valid(v):
                continue
            v.calc = oracle_calc
            e = v.get_potential_energy()
            if np.isfinite(e) and (-12.0 <= e / len(v) <= 0.0):
                train_atoms.append(v)
                train_energies.append(e)

    data_dt = time.perf_counter() - t0
    cfg = EDDPConfig(species=("Ti", "O"), n_ensemble=12, epochs=260, seed=seed)
    eddp = EDDPEnsemble(cfg)
    fit_stats = eddp.fit(train_atoms, train_energies)
    fit_stats["data_gen_time_s"] = data_dt
    fit_stats["n_oracle_points"] = len(train_atoms)
    return eddp, fit_stats


def run_benchmark_for_pressure(oracle_calc, diff_raw_atoms: list[Atoms], diff_gen_time_s: float, pressure_gpa: float):
    print(f"\n{'=' * 90}")
    print(f"BENCHMARK: Ti2O4 at P = {pressure_gpa:.0f} GPa (minimizing H = E + P*V)")
    print(f"{'=' * 90}")
    vol_scale = 0.85 if pressure_gpa >= 20.0 else 1.0
    n_budget = len(diff_raw_atoms)

    # --- Method 1: Direct Random Search (PyXtal) + MACE-MP-0 ---
    t0 = time.perf_counter()
    rs_seeds = generate_random_ti2o4(n_budget, seed=100 + int(pressure_gpa), volume_scale=vol_scale)
    rs_results = []
    for a in rs_seeds:
        rel_a, h, _, ok = relax_with_pressure(a, oracle_calc, pressure_gpa=pressure_gpa, fmax=0.05, steps=50)
        if ok:
            rs_results.append((rel_a, h))
    rs_time = time.perf_counter() - t0
    rs_uniq, rs_hmin = count_unique_low_energy(rs_results)
    rs_best_a = min(rs_results, key=lambda x: x[1])[0]

    # --- Method 2: Random Search + On-the-fly EDDP (train + screen 3x budget + top-5 Oracle verify) ---
    eddp, eddp_stats = build_ephemeral_eddp(oracle_calc, pressure_gpa=pressure_gpa, n_seed_structs=18, seed=200 + int(pressure_gpa))
    eddp_calc = EDDPCalculator(eddp)

    t_screen0 = time.perf_counter()
    n_screen = n_budget * 3  # EDDP lets us screen 3x as many random candidates
    eddp_seeds = generate_random_ti2o4(n_screen, seed=300 + int(pressure_gpa), volume_scale=vol_scale)
    screened = []
    for a in eddp_seeds:
        rel_a, h_eddp, _, ok = relax_with_pressure(a, eddp_calc, pressure_gpa=pressure_gpa, fmax=0.10, steps=35, maxstep=0.05)
        if ok and np.isfinite(h_eddp):
            e_std = eddp_calc.results.get("energy_std_per_atom", 0.0)
            screened.append((rel_a, h_eddp, e_std))
    screen_time = time.perf_counter() - t_screen0

    # Verify top-5 lowest-enthalpy EDDP candidates with Oracle
    t_ver0 = time.perf_counter()
    screened.sort(key=lambda x: x[1])
    eddp_verified = []
    for a, _, _ in screened[:5]:
        rel_a, h_orc, _, ok = relax_with_pressure(a, oracle_calc, pressure_gpa=pressure_gpa, fmax=0.05, steps=50)
        if ok:
            eddp_verified.append((rel_a, h_orc))
    ver_time = time.perf_counter() - t_ver0
    eddp_uniq, eddp_hmin = count_unique_low_energy(eddp_verified)
    eddp_best_a = min(eddp_verified, key=lambda x: x[1])[0]
    eddp_total_time = eddp_stats["data_gen_time_s"] + eddp_stats["fit_time_s"] + screen_time + ver_time

    # --- Method 3: Diffusion CSP (Chemeleon-DNG) Raw vs Oracle-Relaxed ---
    raw_h_list = [enthalpy_per_atom(a, oracle_calc, pressure_gpa=pressure_gpa) for a in diff_raw_atoms]
    diff_raw_hmin = min(raw_h_list)
    diff_raw_best_a = diff_raw_atoms[int(np.argmin(raw_h_list))]

    t_drel0 = time.perf_counter()
    diff_relaxed = []
    for a in diff_raw_atoms:
        rel_a, h_orc, _, ok = relax_with_pressure(a, oracle_calc, pressure_gpa=pressure_gpa, fmax=0.05, steps=50)
        if ok:
            diff_relaxed.append((rel_a, h_orc))
    diff_rel_time = time.perf_counter() - t_drel0
    diff_uniq, diff_hmin = count_unique_low_energy(diff_relaxed)
    diff_best_a = min(diff_relaxed, key=lambda x: x[1])[0]

    print(
        f"EDDP Fit Stats: {eddp_stats['n_oracle_points']} pts | "
        f"active NNLS={eddp_stats['n_active_models']}/{eddp_stats['n_total_models']} | "
        f"train RMSE={eddp_stats['train_rmse_mev']:.1f} meV/at, val RMSE={eddp_stats['val_rmse_mev']:.1f} meV/at | "
        f"fit={eddp_stats['fit_time_s']:.2f}s, screen({n_screen})={screen_time:.2f}s"
    )
    print("\nMethod                         | Min H (eV/at) | Uniq (<=0.1eV) | Best SG (0.1/0.01)   | Wall Time (s)")
    print("-" * 105)
    print(f"1. RSS (PyXtal) + MACE-MP-0    | {rs_hmin:13.4f} | {rs_uniq:14d} | {spacegroup_pair(rs_best_a):20s} | {rs_time:10.2f}")
    print(f"2. RSS + On-the-fly EDDP (3x)  | {eddp_hmin:13.4f} | {eddp_uniq:14d} | {spacegroup_pair(eddp_best_a):20s} | {eddp_total_time:10.2f}")
    print(f"3a. Chemeleon-DNG (Raw)        | {diff_raw_hmin:13.4f} | {'n/a':>14s} | {spacegroup_pair(diff_raw_best_a):20s} | {diff_gen_time_s:10.2f}")
    print(f"3b. Chemeleon-DNG + MACE Rel.  | {diff_hmin:13.4f} | {diff_uniq:14d} | {spacegroup_pair(diff_best_a):20s} | {diff_gen_time_s + diff_rel_time:10.2f}")

    return {
        "pressure_gpa": pressure_gpa,
        "rss_mace": {"h_min": rs_hmin, "unique_low_e": rs_uniq, "best_sg": spacegroup_pair(rs_best_a), "time_s": rs_time},
        "rss_eddp": {
            "h_min": eddp_hmin,
            "unique_low_e": eddp_uniq,
            "best_sg": spacegroup_pair(eddp_best_a),
            "time_s": eddp_total_time,
            "eddp_stats": eddp_stats,
        },
        "diffusion_raw": {"h_min": diff_raw_hmin, "best_sg": spacegroup_pair(diff_raw_best_a), "time_s": diff_gen_time_s},
        "diffusion_relaxed": {
            "h_min": diff_hmin,
            "unique_low_e": diff_uniq,
            "best_sg": spacegroup_pair(diff_best_a),
            "time_s": diff_gen_time_s + diff_rel_time,
        },
    }


def main():
    from chemeleon_dng.sample import sample
    from mace.calculators import mace_mp

    print("Loading MACE-MP-0 (small, CPU float64) as unified Ground-Truth Oracle...")
    oracle_calc = mace_mp(model="small", device="cpu", default_dtype="float64")

    # Generate N=10 diffusion CSP candidates once (Chemeleon-DNG has no pressure input!)
    n_samples = 10
    diff_dir = PROJECT_ROOT / "results" / "mvp_bench_chemeleon"
    if diff_dir.exists():
        for f in diff_dir.glob("sample_*.cif"):
            f.unlink()
    diff_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Sampling {n_samples} Ti2O4 candidates with Chemeleon-DNG CSP on {device}...")
    t0 = time.perf_counter()
    diff_atoms = sample(
        task="csp",
        formulas="Ti2O4",
        num_samples=n_samples,
        batch_size=n_samples,
        output_dir=str(diff_dir),
        device=device,
        save_json=True,
        return_structures=False,
    )
    diff_gen_time = time.perf_counter() - t0
    print(f"Chemeleon-DNG generated {len(diff_atoms)} structures in {diff_gen_time:.2f}s on {device}.")

    summary = []
    for p_gpa in [0.0, 30.0]:
        res = run_benchmark_for_pressure(oracle_calc, diff_atoms, diff_gen_time, pressure_gpa=p_gpa)
        summary.append(res)

    out_json = PROJECT_ROOT / "results" / "mvp_benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved full benchmark summary to: {out_json}")


if __name__ == "__main__":
    main()
