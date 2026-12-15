"""Multi-round Active Learning (Pickard 'chain' analogue) and shared crystal-structure utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.neighborlist import primitive_neighbor_list
from ase.optimize import BFGS
from ase.units import GPa
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from src.eddp_torch import EDDPCalculator, EDDPConfig, EDDPEnsemble


@dataclass
class SystemSpec:
    name: str
    formula: str
    species: tuple[str, ...]
    counts: tuple[int, ...]
    pressure_gpa: float
    d_min_cut: float
    vol_range: tuple[float, float]
    energy_window: tuple[float, float]  # valid H/atom bounds (eV/atom)
    r_rep: float
    rcut2: float = 5.2
    rcut3: float = 3.8
    vol_factor: float = 1.0
    train_formulas: tuple[tuple[tuple[str, ...], tuple[int, ...]], ...] | None = None


def min_interatomic_distance(atoms: Atoms, cutoff: float = 3.0) -> float:
    d = primitive_neighbor_list("d", pbc=atoms.pbc, cell=atoms.cell.array, positions=atoms.positions, cutoff=cutoff)
    return float(d.min()) if len(d) > 0 else cutoff


def is_physically_valid(atoms: Atoms, d_min_cut: float, vol_range: tuple[float, float]) -> bool:
    vol_per_atom = abs(atoms.get_volume()) / max(len(atoms), 1)
    if not (vol_range[0] <= vol_per_atom <= vol_range[1]):
        return False
    # Reject severely skewed/collapsed cells
    lengths = atoms.cell.lengths()
    if np.any(lengths < 1.8) or (lengths.max() / max(lengths.min(), 1e-6) > 8.0):
        return False
    return min_interatomic_distance(atoms) >= d_min_cut


def generate_random_crystals(
    species: tuple[str, ...],
    counts: tuple[int, ...],
    n: int,
    seed: int = 0,
    vol_factor: float = 1.0,
) -> list[Atoms]:
    """Generate diverse symmetric random crystals using PyXtal (pure-Python AIRSS buildcell analogue)."""
    from pyxtal import pyxtal

    rng = np.random.default_rng(seed)
    # Broad pool spanning triclinic, monoclinic, orthorhombic, tetragonal, trigonal/hexagonal, cubic
    sg_pool = [1, 2, 11, 12, 14, 15, 36, 58, 60, 62, 63, 71, 123, 136, 139, 141, 166, 191, 194, 225, 227]
    structures: list[Atoms] = []
    attempts = 0
    while len(structures) < n and attempts < n * 35:
        attempts += 1
        sg = int(rng.choice(sg_pool))
        c = pyxtal()
        try:
            c.from_random(3, sg, list(species), list(counts), factor=vol_factor)
            if c.valid:
                a = c.to_ase()
                if abs(a.get_volume()) > 1.0:
                    structures.append(a)
        except Exception:
            continue
    return structures


def enthalpy_per_atom(atoms: Atoms, calc, pressure_gpa: float = 0.0) -> float:
    a = atoms.copy()
    a.calc = calc
    p_ev_a3 = pressure_gpa * GPa
    return (a.get_potential_energy() + p_ev_a3 * abs(a.get_volume())) / len(a)


def relax_with_pressure(
    atoms: Atoms,
    calc,
    spec: SystemSpec,
    fmax: float = 0.05,
    steps: int = 60,
    maxstep: float = 0.08,
) -> tuple[Atoms, float, int, bool]:
    """Variable-cell relaxation minimizing H = E + P*V with physical validity checks."""
    a = atoms.copy()
    a.calc = calc
    p_ev_a3 = spec.pressure_gpa * GPa
    try:
        ecf = FrechetCellFilter(a, scalar_pressure=p_ev_a3)
        opt = BFGS(ecf, logfile=None, maxstep=maxstep)
        opt.run(fmax=fmax, steps=steps)
        if not is_physically_valid(a, spec.d_min_cut, spec.vol_range):
            return a, float("inf"), opt.nsteps, False
        e_tot = a.get_potential_energy()
        vol = abs(a.get_volume())
        h_per_atom = (e_tot + p_ev_a3 * vol) / len(a)
        if not (spec.energy_window[0] <= h_per_atom <= spec.energy_window[1]):
            return a, float("inf"), opt.nsteps, False
        return a, float(h_per_atom), int(opt.nsteps), True
    except Exception:
        return a, float("inf"), 0, False


def get_spacegroup_info(atoms: Atoms) -> dict | None:
    try:
        s = AseAtomsAdaptor.get_structure(atoms)
        sga01 = SpacegroupAnalyzer(s, symprec=0.1)
        sga001 = SpacegroupAnalyzer(s, symprec=0.01)
        num01 = int(sga01.get_space_group_number())
        num001 = int(sga001.get_space_group_number())
        return {
            "sg_01": sga01.get_space_group_symbol(),
            "sg_num_01": num01,
            "sg_001": sga001.get_space_group_symbol(),
            "sg_num_001": num001,
            "crystal_system_01": sga01.get_crystal_system(),
            "crystal_system_001": sga001.get_crystal_system(),
            "degraded": bool(num001 < num01),
        }
    except Exception:
        return None


def deduplicate_structures(
    entries: Sequence[tuple[Atoms, float]],
    h_ref: float | None = None,
    window_ev: float = 0.10,
) -> list[tuple[Atoms, float]]:
    valid = [(a, h) for a, h in entries if np.isfinite(h)]
    if not valid:
        return []
    base_h = min(h for _, h in valid) if h_ref is None else h_ref
    low = [(a, h) for a, h in valid if h <= base_h + window_ev]
    matcher = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0)
    unique: list[tuple[Atoms, float]] = []
    unique_pmg = []
    for a, h in sorted(low, key=lambda x: x[1]):
        s = AseAtomsAdaptor.get_structure(a)
        if not any(matcher.fit(s, u) for u in unique_pmg):
            unique.append((a, h))
            unique_pmg.append(s)
    return unique


def _make_distortions(
    base_atoms: Atoms,
    oracle_calc,
    spec: SystemSpec,
    rng: np.random.Generator,
    n_variants: int = 4,
    rattle_max: float = 0.08,
) -> list[tuple[Atoms, float, np.ndarray]]:
    """Generate equilibrium + rattled + strained configurations with Oracle energies AND forces."""
    out: list[tuple[Atoms, float, np.ndarray]] = []
    for k in range(n_variants):
        v = base_atoms.copy()
        if k == 0:
            pass
        elif k == 1:
            v.rattle(stdev=rattle_max * 0.5, seed=int(rng.integers(1, 100000)))
        elif k == 2:
            scale = float(rng.uniform(0.95, 1.05))
            v.set_cell(v.cell * scale, scale_atoms=True)
            v.rattle(stdev=rattle_max * 0.6, seed=int(rng.integers(1, 100000)))
        else:
            shear = np.eye(3) + rng.uniform(-0.04, 0.04, size=(3, 3))
            shear = 0.5 * (shear + shear.T)
            v.set_cell(v.cell.array @ shear, scale_atoms=True)
            v.rattle(stdev=rattle_max, seed=int(rng.integers(1, 100000)))
        if not is_physically_valid(v, spec.d_min_cut, spec.vol_range):
            continue
        v.calc = oracle_calc
        try:
            e = float(v.get_potential_energy())
            f = np.asarray(v.get_forces(), dtype=np.float64)
            e_pa = e / len(v)
            if (
                np.isfinite(e_pa)
                and np.all(np.isfinite(f))
                and np.abs(f).max() < 20.0
                and (spec.energy_window[0] <= e_pa <= spec.energy_window[1])
            ):
                out.append((v, e, f))
        except Exception:
            continue
    return out


def relax_and_harvest_trajectory(
    atoms: Atoms,
    calc,
    spec: SystemSpec,
    fmax: float = 0.08,
    steps: int = 20,
    maxstep: float = 0.08,
    keep_frames: int = 4,
) -> tuple[Atoms, list[tuple[Atoms, float, np.ndarray]], int, bool]:
    """Relax with variable cell and harvest up to keep_frames free trajectory snapshots (energy + forces)."""
    a = atoms.copy()
    a.calc = calc
    p_ev_a3 = spec.pressure_gpa * GPa
    traj: list[tuple[Atoms, float, np.ndarray]] = []

    def _record():
        if is_physically_valid(a, spec.d_min_cut, spec.vol_range):
            e_tot = float(a.get_potential_energy())
            f_arr = np.asarray(a.get_forces(), dtype=np.float64)
            e_pa = e_tot / len(a)
            if (
                np.isfinite(e_pa)
                and np.all(np.isfinite(f_arr))
                and np.abs(f_arr).max() < 20.0
                and (spec.energy_window[0] <= e_pa <= spec.energy_window[1])
            ):
                traj.append((a.copy(), e_tot, f_arr.copy()))

    try:
        ecf = FrechetCellFilter(a, scalar_pressure=p_ev_a3)
        opt = BFGS(ecf, logfile=None, maxstep=maxstep)
        opt.attach(_record, interval=max(1, steps // max(keep_frames - 1, 1)))
        opt.run(fmax=fmax, steps=steps)
        _record()
        if not is_physically_valid(a, spec.d_min_cut, spec.vol_range):
            return a, traj, int(opt.nsteps), False
        if len(traj) > keep_frames:
            idxs = np.linspace(0, len(traj) - 1, keep_frames, dtype=int)
            traj = [traj[i] for i in sorted(set(idxs.tolist()))]
        return a, traj, int(opt.nsteps), True
    except Exception:
        return a, traj, 0, False


def train_eddp_active_learning(
    oracle_calc,
    spec: SystemSpec,
    n_init_seeds: int = 24,
    n_al_rounds: int = 3,
    n_explore_per_round: int = 24,
    n_select_low_e: int = 8,
    n_select_high_u: int = 8,
    seed: int = 42,
    verbose: bool = True,
) -> tuple[EDDPEnsemble, dict]:
    """Run Pickard-style multi-round active learning ('chain') with Energy+Force supervision & cached Jacobians."""
    rng = np.random.default_rng(seed)
    t_total0 = time.perf_counter()

    train_comps = spec.train_formulas or ((spec.species, spec.counts),)

    # --- 1. Fixed, strictly independent held-out low-energy test set ---
    holdout_atoms: list[Atoms] = []
    holdout_energies: list[float] = []
    ho_seeds = generate_random_crystals(spec.species, spec.counts, n=16, seed=seed + 9999, vol_factor=spec.vol_factor)
    for s in ho_seeds:
        rel_a, _, _, ok = relax_with_pressure(s, oracle_calc, spec, fmax=0.06, steps=30)
        if not ok:
            continue
        for v, e, _ in _make_distortions(rel_a, oracle_calc, spec, rng, n_variants=3, rattle_max=0.04):
            holdout_atoms.append(v)
            holdout_energies.append(e)

    if holdout_energies:
        ho_epa = np.array([e / len(a) for a, e in zip(holdout_atoms, holdout_energies)])
        keep_ho = ho_epa <= (ho_epa.min() + 0.6)
        holdout_atoms = [a for a, k in zip(holdout_atoms, keep_ho) if k]
        holdout_energies = [e for e, k in zip(holdout_energies, keep_ho) if k]

    cfg = EDDPConfig(
        species=spec.species,
        rcut2=spec.rcut2,
        rcut3=spec.rcut3,
        r_rep=spec.r_rep,
        hidden_dim=16,
        n_ensemble=12,
        adam_epochs=500,
        weight_decay=5e-4,
        force_weight=0.02,
        seed=seed,
    )
    cache_helper = EDDPEnsemble(cfg)

    # --- 2. Round 0: Initial ephemeral data (free trajectory snapshots + local rattles) ---
    t_data0 = time.perf_counter()
    pool_atoms: list[Atoms] = []
    pool_energies: list[float] = []
    pool_forces: list[np.ndarray] = []
    pool_groups: list[int] = []
    pool_caches: list[dict] = []
    oracle_relax_calls = 0
    next_group_id = 0

    def _add_item(a: Atoms, e: float, f: np.ndarray, gid: int):
        pool_atoms.append(a)
        pool_energies.append(e)
        pool_forces.append(f)
        pool_groups.append(gid)
        pool_caches.append(cache_helper._precompute_struct_cache(a, need_jacobian=True))

    seeds_per_comp = max(6, n_init_seeds // len(train_comps))
    for c_idx, (sp, cnt) in enumerate(train_comps):
        init_seeds = generate_random_crystals(sp, cnt, n=seeds_per_comp, seed=seed + 100 * c_idx, vol_factor=spec.vol_factor)
        for s in init_seeds:
            rel_a, traj, nsteps, ok = relax_and_harvest_trajectory(
                s, oracle_calc, spec, fmax=0.08, steps=20, keep_frames=3
            )
            oracle_relax_calls += max(nsteps, 1)
            gid = next_group_id
            next_group_id += 1
            for a_tr, e_tr, f_tr in traj:
                _add_item(a_tr, e_tr, f_tr, gid)
            if ok:
                for v, e, f in _make_distortions(rel_a, oracle_calc, spec, rng, n_variants=3, rattle_max=0.05):
                    _add_item(v, e, f, gid)
                    oracle_relax_calls += 1

    def _filter_wide_energy(max_above_min: float = 4.0):
        nonlocal pool_atoms, pool_energies, pool_forces, pool_groups, pool_caches
        epa = np.array([e / len(a) for a, e in zip(pool_atoms, pool_energies)])
        # Robust 5th-percentile anchor prevents any single outlier from purging valid structures
        e_anchor = float(np.percentile(epa, 5))
        keep = (epa >= spec.energy_window[0]) & (epa <= e_anchor + max_above_min)
        pool_atoms = [x for x, k in zip(pool_atoms, keep) if k]
        pool_energies = [x for x, k in zip(pool_energies, keep) if k]
        pool_forces = [x for x, k in zip(pool_forces, keep) if k]
        pool_groups = [x for x, k in zip(pool_groups, keep) if k]
        pool_caches = [x for x, k in zip(pool_caches, keep) if k]

    _filter_wide_energy()
    init_data_time = time.perf_counter() - t_data0

    def _eval_holdout(model: EDDPEnsemble) -> tuple[float, float, list[dict]]:
        errs = []
        cal_points = []
        for a, e_true in zip(holdout_atoms, holdout_energies):
            e_pred, e_std = model.predict_energy_and_std(a)
            err_pa = abs(e_pred - e_true) / len(a)
            errs.append(err_pa)
            cal_points.append(
                {
                    "true_e_pa": float(e_true / len(a)),
                    "pred_e_pa": float(e_pred / len(a)),
                    "abs_err_mev": float(err_pa * 1000.0),
                    "std_mev": float(e_std * 1000.0),
                }
            )
        rmse_mev = float(np.sqrt(np.mean(np.square(errs))) * 1000.0) if errs else float("nan")
        mae_mev = float(np.mean(errs) * 1000.0) if errs else float("nan")
        return rmse_mev, mae_mev, cal_points

    # Fix validation groups from Round 0 so AL validation metrics & NNLS are strictly comparable across rounds
    uniq_g0 = np.unique(np.asarray(pool_groups, dtype=np.int64))
    n_val_g0 = max(4, int(round(len(uniq_g0) * 0.22)))
    fixed_val_groups = set(rng.choice(uniq_g0, size=n_val_g0, replace=False).tolist())

    history = []
    eddp = EDDPEnsemble(cfg)
    fit_stats = eddp.fit(
        pool_atoms,
        pool_energies,
        forces=pool_forces,
        group_ids=pool_groups,
        fixed_val_groups=fixed_val_groups,
        struct_caches=pool_caches,
    )
    ho_rmse_mev, ho_mae_mev, cal_points = _eval_holdout(eddp)
    best_eddp = eddp
    best_val_low_e = fit_stats["low_e_val_rmse_mev"]
    history.append(
        {
            "round": 0,
            "n_pool": len(pool_atoms),
            "train_rmse_mev": fit_stats["train_rmse_mev"],
            "val_rmse_mev": fit_stats["val_rmse_mev"],
            "low_e_val_rmse_mev": fit_stats["low_e_val_rmse_mev"],
            "val_force_rmse_eva": fit_stats["val_force_rmse_eva"],
            "holdout_rmse_mev": ho_rmse_mev,
            "holdout_mae_mev": ho_mae_mev,
            "n_active_models": fit_stats["n_active_models"],
            "fit_time_s": fit_stats["fit_time_s"],
            "nnls_weights": fit_stats["nnls_weights"],
        }
    )
    if verbose:
        print(
            f"  [AL Round 0] pool={len(pool_atoms):3d} | val_lowE={fit_stats['low_e_val_rmse_mev']:5.1f} meV/at | "
            f"F_val={fit_stats['val_force_rmse_eva']:.3f} eV/A | "
            f"holdout_RMSE={ho_rmse_mev:5.1f} (MAE={ho_mae_mev:4.1f}) meV/at | NNLS={fit_stats['n_active_models']}/12 | "
            f"fit={fit_stats['fit_time_s']:.2f}s"
        )

    # --- 3. Active Learning Rounds 1..n_al_rounds ---
    for r in range(1, n_al_rounds + 1):
        t_r0 = time.perf_counter()
        eddp_calc = EDDPCalculator(eddp)

        candidates: list[tuple[Atoms, float, float]] = []
        exp_per_comp = max(6, n_explore_per_round // len(train_comps))
        for c_idx, (sp, cnt) in enumerate(train_comps):
            exp_seeds = generate_random_crystals(
                sp, cnt, n=exp_per_comp, seed=seed + 1000 * r + 77 * c_idx, vol_factor=spec.vol_factor
            )
            for s in exp_seeds:
                rel_a, h_eddp, _, ok = relax_with_pressure(s, eddp_calc, spec, fmax=0.10, steps=25, maxstep=0.05)
                if ok and np.isfinite(h_eddp):
                    _, e_std = eddp.predict_energy_and_std(rel_a)
                    candidates.append((rel_a, h_eddp, e_std))

        selected: list[Atoms] = []
        if candidates:
            by_h = sorted(candidates, key=lambda x: x[1])
            by_u = sorted(candidates, key=lambda x: x[2], reverse=True)
            for a, _, _ in by_h[:n_select_low_e]:
                selected.append(a)
            for a, _, _ in by_u[:n_select_high_u]:
                selected.append(a)

        n_added = 0
        for a in selected:
            rel_a, traj, nsteps, ok = relax_and_harvest_trajectory(
                a, oracle_calc, spec, fmax=0.08, steps=16, keep_frames=2
            )
            oracle_relax_calls += max(nsteps, 1)
            gid = next_group_id
            next_group_id += 1
            for a_tr, e_tr, f_tr in traj:
                _add_item(a_tr, e_tr, f_tr, gid)
                n_added += 1
            if ok:
                for v, e, f in _make_distortions(rel_a, oracle_calc, spec, rng, n_variants=2, rattle_max=0.04):
                    _add_item(v, e, f, gid)
                    oracle_relax_calls += 1
                    n_added += 1

        _filter_wide_energy()

        cfg.seed = seed + 17 * r
        eddp = EDDPEnsemble(cfg)
        fit_stats = eddp.fit(
            pool_atoms,
            pool_energies,
            forces=pool_forces,
            group_ids=pool_groups,
            fixed_val_groups=fixed_val_groups,
            struct_caches=pool_caches,
        )
        ho_rmse_mev, ho_mae_mev, cal_points = _eval_holdout(eddp)
        if fit_stats["low_e_val_rmse_mev"] <= best_val_low_e:
            best_val_low_e = fit_stats["low_e_val_rmse_mev"]
            best_eddp = eddp
        round_dt = time.perf_counter() - t_r0
        history.append(
            {
                "round": r,
                "n_pool": len(pool_atoms),
                "n_added": n_added,
                "train_rmse_mev": fit_stats["train_rmse_mev"],
                "val_rmse_mev": fit_stats["val_rmse_mev"],
                "low_e_val_rmse_mev": fit_stats["low_e_val_rmse_mev"],
                "val_force_rmse_eva": fit_stats["val_force_rmse_eva"],
                "holdout_rmse_mev": ho_rmse_mev,
                "holdout_mae_mev": ho_mae_mev,
                "n_active_models": fit_stats["n_active_models"],
                "fit_time_s": fit_stats["fit_time_s"],
                "round_time_s": round_dt,
                "nnls_weights": fit_stats["nnls_weights"],
            }
        )
        if verbose:
            print(
                f"  [AL Round {r}] pool={len(pool_atoms):3d} (+{n_added:2d}) | val_lowE={fit_stats['low_e_val_rmse_mev']:5.1f} meV/at | "
                f"F_val={fit_stats['val_force_rmse_eva']:.3f} eV/A | "
                f"holdout_RMSE={ho_rmse_mev:5.1f} (MAE={ho_mae_mev:4.1f}) meV/at | NNLS={fit_stats['n_active_models']}/12 | "
                f"round={round_dt:.2f}s"
            )

    # Return best-validation checkpoint across AL rounds
    best_ho_rmse, best_ho_mae, best_cal = _eval_holdout(best_eddp)
    total_al_time = time.perf_counter() - t_total0
    meta = {
        "total_al_time_s": total_al_time,
        "init_data_time_s": init_data_time,
        "oracle_eval_steps": oracle_relax_calls,
        "final_pool_size": len(pool_atoms),
        "final_val_rmse_mev": history[-1]["val_rmse_mev"],
        "best_low_e_val_rmse_mev": best_val_low_e,
        "final_low_e_val_rmse_mev": history[-1]["low_e_val_rmse_mev"],
        "final_val_force_rmse_eva": history[-1]["val_force_rmse_eva"],
        "final_holdout_rmse_mev": best_ho_rmse,
        "final_holdout_mae_mev": best_ho_mae,
        "history": history,
        "uncertainty_calibration": best_cal,
    }
    return best_eddp, meta
