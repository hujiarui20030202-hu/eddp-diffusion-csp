"""Publication-grade multi-system benchmark comparing:
  1. Direct Random Structure Search (PyXtal) + Universal MLIP (MACE-MP-0)
  2. Multi-Round Active-Learning EDDP (Pickard 2022 PyTorch/NNLS) + High-Throughput RSS Screening
  3. Generative Diffusion Model (Chemeleon-DNG CSP): Raw vs MACE-MP-0 Post-Relaxed

Test Systems (covering In-Distribution, High-Pressure OOD, Covalent Scaling, Size Transfer, and Complex Multicenter Bonding):
  1. Ti2O4 @ 0 GPa        (N_base=60, N_eddp_screen=150)
  2. Ti2O4 @ 30 GPa       (N_base=60, N_eddp_screen=150; minimizes enthalpy H = E + P*V)
  3. C4 @ 0 GPa           (N_base=60, N_eddp_screen=150; EDDP trained on C4 + C8)
  4. C12 @ 0 GPa Transfer (N_base=50, N_eddp_screen=120; ZERO-SHOT size transfer from C4+C8 EDDP!)
  5. B12 @ 0 GPa          (N_base=50, N_eddp_screen=120; EDDP trained on B6 + B12)

Saves per-system checkpoint JSONs under results/paper_bench/ and an aggregated master JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.build import bulk
from ase.units import GPa

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from src.active_learning import (
    SystemSpec,
    deduplicate_structures,
    enthalpy_per_atom,
    generate_random_crystals,
    get_spacegroup_info,
    is_physically_valid,
    min_interatomic_distance,
    relax_with_pressure,
    train_eddp_active_learning,
)
from src.eddp_torch import EDDPCalculator, EDDPEnsemble


def build_system_specs() -> dict[str, tuple[SystemSpec, dict]]:
    """Define the 5 benchmark systems and their sampling budgets."""
    return {
        "Ti2O4_0GPa": (
            SystemSpec(
                name="Ti2O4_0GPa",
                formula="Ti2O4",
                species=("Ti", "O"),
                counts=(2, 4),
                pressure_gpa=0.0,
                d_min_cut=1.40,
                vol_range=(6.0, 40.0),
                energy_window=(-9.3, -2.0),
                r_rep=1.45,
                rcut2=5.4,
                rcut3=3.8,
                vol_factor=1.0,
            ),
            {"n_base": 60, "n_eddp_screen": 150, "n_eddp_verify": 25, "n_init": 24, "n_al_rounds": 3},
        ),
        "Ti2O4_30GPa": (
            SystemSpec(
                name="Ti2O4_30GPa",
                formula="Ti2O4",
                species=("Ti", "O"),
                counts=(2, 4),
                pressure_gpa=30.0,
                d_min_cut=1.30,
                vol_range=(5.0, 35.0),
                energy_window=(-8.5, 1.0),
                r_rep=1.38,
                rcut2=5.2,
                rcut3=3.7,
                vol_factor=0.82,
            ),
            {
                "n_base": 60,
                "n_eddp_screen": 150,
                "n_eddp_verify": 25,
                "n_init": 24,
                "n_al_rounds": 3,
                "reuse_diffusion_from": "Ti2O4_0GPa",
            },
        ),
        "C4_0GPa": (
            SystemSpec(
                name="C4_0GPa",
                formula="C4",
                species=("C",),
                counts=(4,),
                pressure_gpa=0.0,
                d_min_cut=1.15,
                vol_range=(4.5, 32.0),
                energy_window=(-9.5, -2.0),
                r_rep=1.18,
                rcut2=4.6,
                rcut3=3.4,
                vol_factor=0.95,
                train_formulas=((("C",), (4,)), (("C",), (8,))),
            ),
            {"n_base": 60, "n_eddp_screen": 150, "n_eddp_verify": 25, "n_init": 26, "n_al_rounds": 3},
        ),
        "C12_0GPa_Transfer": (
            SystemSpec(
                name="C12_0GPa_Transfer",
                formula="C12",
                species=("C",),
                counts=(12,),
                pressure_gpa=0.0,
                d_min_cut=1.15,
                vol_range=(4.5, 32.0),
                energy_window=(-9.5, -2.0),
                r_rep=1.18,
                rcut2=4.6,
                rcut3=3.4,
                vol_factor=0.95,
                train_formulas=((("C",), (4,)), (("C",), (8,))),
            ),
            {
                "n_base": 50,
                "n_eddp_screen": 120,
                "n_eddp_verify": 25,
                "n_init": 26,
                "n_al_rounds": 3,
                "reuse_eddp_from": "C4_0GPa",
            },
        ),
        "B12_0GPa": (
            SystemSpec(
                name="B12_0GPa",
                formula="B12",
                species=("B",),
                counts=(12,),
                pressure_gpa=0.0,
                d_min_cut=1.35,
                vol_range=(5.0, 30.0),
                energy_window=(-7.5, -1.5),
                r_rep=1.40,
                rcut2=5.0,
                rcut3=3.6,
                vol_factor=0.92,
                train_formulas=((("B",), (6,)), (("B",), (12,))),
            ),
            {"n_base": 50, "n_eddp_screen": 120, "n_eddp_verify": 25, "n_init": 24, "n_al_rounds": 3},
        ),
    }


def sample_chemeleon(formula: str, n_samples: int, out_dir: Path, device: str) -> tuple[list[Atoms], float]:
    from chemeleon_dng.sample import sample

    if out_dir.exists():
        for f in out_dir.glob("sample_*.cif"):
            f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_size = min(20, n_samples)
    t0 = time.perf_counter()
    atoms_list = sample(
        task="csp",
        formulas=formula,
        num_samples=n_samples,
        batch_size=batch_size,
        output_dir=str(out_dir),
        device=device,
        save_json=True,
        return_structures=False,
    )
    dt = time.perf_counter() - t0
    return atoms_list, dt


def run_single_system(
    spec: SystemSpec,
    cfg_dict: dict,
    oracle_calc,
    diff_device: str,
    cached_diffusion: dict[str, tuple[list[Atoms], float]],
    cached_eddps: dict[str, tuple[EDDPEnsemble, dict]],
    out_dir: Path,
) -> dict:
    print(f"\n{'#' * 92}")
    print(
        f"# SYSTEM: {spec.name} ({spec.formula}, P={spec.pressure_gpa:.0f} GPa) | "
        f"N_base={cfg_dict['n_base']}, N_eddp_screen={cfg_dict['n_eddp_screen']}"
    )
    print(f"{'#' * 92}")

    n_base = cfg_dict["n_base"]
    n_eddp_screen = cfg_dict["n_eddp_screen"]
    n_eddp_verify = cfg_dict["n_eddp_verify"]

    # =========================================================================
    # METHOD 1: Direct Random Structure Search (PyXtal) + MACE-MP-0
    # =========================================================================
    print(f"\n[1/3] Running Direct RSS (PyXtal) + MACE-MP-0 (N={n_base})...")
    t_rss0 = time.perf_counter()
    rss_seeds = generate_random_crystals(
        spec.species, spec.counts, n=n_base, seed=1000 + abs(hash(spec.name)) % 10000, vol_factor=spec.vol_factor
    )
    rss_records = []
    rss_atoms_valid = []
    for idx, seed_a in enumerate(rss_seeds):
        rel_a, h_val, nsteps, ok = relax_with_pressure(seed_a, oracle_calc, spec, fmax=0.05, steps=55)
        elapsed = time.perf_counter() - t_rss0
        sg_info = get_spacegroup_info(rel_a) if ok else None
        rss_records.append(
            {
                "idx": idx,
                "valid": ok,
                "h_pa": h_val if ok else None,
                "nsteps": nsteps,
                "cum_time_s": elapsed,
                "sg": sg_info,
            }
        )
        if ok:
            rss_atoms_valid.append((rel_a, h_val))
    rss_total_time = time.perf_counter() - t_rss0
    rss_h_vals = [r["h_pa"] for r in rss_records if r["valid"]]
    print(
        f"  -> RSS+MACE done in {rss_total_time:.1f}s | valid={len(rss_h_vals)}/{n_base} | "
        f"min H = {min(rss_h_vals):.4f} eV/at"
    )

    # =========================================================================
    # METHOD 2: Multi-Round Active-Learning EDDP + High-Throughput RSS Screening
    # =========================================================================
    reuse_eddp_key = cfg_dict.get("reuse_eddp_from")
    if reuse_eddp_key and reuse_eddp_key in cached_eddps:
        print(f"\n[2/3] Reusing Zero-Shot Small-Cell EDDP from {reuse_eddp_key} for {spec.name}...")
        eddp, base_al_meta = cached_eddps[reuse_eddp_key]
        al_time_charged = 0.0  # Amortized zero-shot transfer!
        # Evaluate transfer calibration on target system's RSS relaxed structures!
        transfer_cal = []
        for a_ref, h_ref in rss_atoms_valid[:30]:
            e_pred, e_std = eddp.predict_energy_and_std(a_ref)
            a_ref_copy = a_ref.copy()
            a_ref_copy.calc = oracle_calc
            e_true = float(a_ref_copy.get_potential_energy())
            transfer_cal.append(
                {
                    "true_e_pa": e_true / len(a_ref),
                    "pred_e_pa": e_pred / len(a_ref),
                    "abs_err_mev": abs(e_pred - e_true) / len(a_ref) * 1000.0,
                    "std_mev": e_std * 1000.0,
                }
            )
        transfer_rmse = float(np.sqrt(np.mean([p["abs_err_mev"] ** 2 for p in transfer_cal]))) if transfer_cal else float("nan")
        al_meta = {
            **base_al_meta,
            "reused_from": reuse_eddp_key,
            "charged_al_time_s": 0.0,
            "transfer_rmse_mev": transfer_rmse,
            "uncertainty_calibration": transfer_cal,
        }
        print(f"  -> Zero-shot transfer RMSE on unseen {spec.formula}: {transfer_rmse:.1f} meV/at")
    else:
        print(f"\n[2/3] Training Multi-Round Active-Learning EDDP ({cfg_dict['n_al_rounds']} rounds)...")
        eddp, al_meta = train_eddp_active_learning(
            oracle_calc,
            spec,
            n_init_seeds=cfg_dict["n_init"],
            n_al_rounds=cfg_dict["n_al_rounds"],
            n_explore_per_round=24,
            n_select_low_e=8,
            n_select_high_u=8,
            seed=42 + abs(hash(spec.name)) % 1000,
            verbose=True,
        )
        al_time_charged = al_meta["total_al_time_s"]
        al_meta["charged_al_time_s"] = al_time_charged
        cached_eddps[spec.name] = (eddp, al_meta)

    # High-throughput screening with EDDP
    print(f"  -> Screening {n_eddp_screen} random {spec.formula} cells with EDDP...")
    eddp_calc = EDDPCalculator(eddp)
    t_scr0 = time.perf_counter()
    screen_seeds = generate_random_crystals(
        spec.species, spec.counts, n=n_eddp_screen, seed=5000 + abs(hash(spec.name)) % 10000, vol_factor=spec.vol_factor
    )
    screened_candidates = []
    for idx, seed_a in enumerate(screen_seeds):
        rel_a, h_eddp, nsteps, ok = relax_with_pressure(seed_a, eddp_calc, spec, fmax=0.08, steps=30, maxstep=0.05)
        if ok and np.isfinite(h_eddp):
            _, e_std = eddp.predict_energy_and_std(rel_a)
            screened_candidates.append((idx, rel_a, h_eddp, e_std, time.perf_counter() - t_scr0))
    screen_time = time.perf_counter() - t_scr0

    # Verify top-K lowest-enthalpy EDDP candidates (plus evaluate Oracle vs EDDP calibration on screened set!)
    screened_candidates.sort(key=lambda x: x[2])
    top_k = screened_candidates[:n_eddp_verify]
    print(
        f"  -> Screened {len(screened_candidates)}/{n_eddp_screen} valid in {screen_time:.1f}s "
        f"({screen_time / max(n_eddp_screen, 1):.2f}s/struct). Verifying top-{len(top_k)} with Oracle..."
    )
    t_ver0 = time.perf_counter()
    eddp_verified_records = []
    eddp_atoms_valid = []
    screen_calibration = []
    for rank, (orig_idx, cand_a, h_eddp, e_std, scr_t) in enumerate(top_k):
        # Single-point Oracle error BEFORE relaxation -> true EDDP prediction calibration
        e_eddp_sp, std_sp = eddp.predict_energy_and_std(cand_a)
        a_sp = cand_a.copy()
        a_sp.calc = oracle_calc
        try:
            e_orc_sp = float(a_sp.get_potential_energy())
            if np.isfinite(e_orc_sp):
                screen_calibration.append(
                    {
                        "true_e_pa": e_orc_sp / len(cand_a),
                        "pred_e_pa": e_eddp_sp / len(cand_a),
                        "abs_err_mev": abs(e_eddp_sp - e_orc_sp) / len(cand_a) * 1000.0,
                        "std_mev": std_sp * 1000.0,
                        "source": "screened_top_k",
                    }
                )
        except Exception:
            pass

        rel_a, h_orc, nsteps, ok = relax_with_pressure(cand_a, oracle_calc, spec, fmax=0.05, steps=55)
        ver_elapsed = time.perf_counter() - t_ver0
        sg_info = get_spacegroup_info(rel_a) if ok else None
        eddp_verified_records.append(
            {
                "rank": rank,
                "screen_idx": orig_idx,
                "valid": ok,
                "h_eddp_pa": h_eddp,
                "h_pa": h_orc if ok else None,
                "eddp_std_mev": e_std * 1000.0,
                "nsteps": nsteps,
                "cum_time_s": al_time_charged + screen_time + ver_elapsed,
                "sg": sg_info,
            }
        )
        if ok:
            eddp_atoms_valid.append((rel_a, h_orc))
    verify_time = time.perf_counter() - t_ver0
    eddp_total_time = al_time_charged + screen_time + verify_time
    eddp_h_vals = [r["h_pa"] for r in eddp_verified_records if r["valid"]]
    print(
        f"  -> EDDP pipeline done in {eddp_total_time:.1f}s (AL={al_time_charged:.1f}s, screen={screen_time:.1f}s, "
        f"verify={verify_time:.1f}s) | min H = {min(eddp_h_vals):.4f} eV/at"
    )

    # Also build synthetic per-budget convergence trace for EDDP (for budgets N <= n_eddp_screen)
    # For any sub-budget M, take the best candidates whose screen_idx < M that were verified (or verify best-in-prefix)
    # To make H_min(N) exact for EDDP across N = 1..n_eddp_screen, also verify the running-best EDDP prefix!
    eddp_prefix_best_h = []
    running_best_eddp = float("inf")
    running_best_orc = float("inf")
    # Map orig_idx -> verified h_orc if already verified
    verified_map = {r["screen_idx"]: r["h_pa"] for r in eddp_verified_records if r["valid"]}
    cand_by_idx = {c[0]: c for c in screened_candidates}
    for m_idx in range(n_eddp_screen):
        if m_idx in cand_by_idx:
            _, cand_a, h_eddp, _, _ = cand_by_idx[m_idx]
            if h_eddp < running_best_eddp:
                running_best_eddp = h_eddp
                if m_idx in verified_map:
                    h_o = verified_map[m_idx]
                else:
                    _, h_o, _, ok = relax_with_pressure(cand_a, oracle_calc, spec, fmax=0.05, steps=45)
                    if not ok:
                        h_o = float("inf")
                if h_o < running_best_orc:
                    running_best_orc = h_o
        eddp_prefix_best_h.append(running_best_orc if np.isfinite(running_best_orc) else None)

    # =========================================================================
    # METHOD 3: Diffusion CSP (Chemeleon-DNG) — Raw & MACE-MP-0 Relaxed
    # =========================================================================
    reuse_diff_key = cfg_dict.get("reuse_diffusion_from")
    if reuse_diff_key and reuse_diff_key in cached_diffusion:
        print(f"\n[3/3] Reusing 0-GPa Chemeleon-DNG samples from {reuse_diff_key} (diffusion has no pressure input)...")
        diff_raw_atoms, diff_gen_time = cached_diffusion[reuse_diff_key]
    else:
        print(f"\n[3/3] Sampling Chemeleon-DNG CSP for {spec.formula} (N={n_base}) on {diff_device}...")
        diff_dir = out_dir / f"chemeleon_cifs_{spec.name}"
        diff_raw_atoms, diff_gen_time = sample_chemeleon(spec.formula, n_base, diff_dir, diff_device)
        cached_diffusion[spec.name] = (diff_raw_atoms, diff_gen_time)
        print(f"  -> Generated {len(diff_raw_atoms)} structures in {diff_gen_time:.1f}s ({diff_gen_time/len(diff_raw_atoms):.2f}s/struct)")

    diff_raw_records = []
    diff_rel_records = []
    diff_rel_atoms_valid = []
    t_drel0 = time.perf_counter()
    for idx, raw_a in enumerate(diff_raw_atoms):
        raw_valid = is_physically_valid(raw_a, spec.d_min_cut * 0.85, spec.vol_range)
        try:
            h_raw = enthalpy_per_atom(raw_a, oracle_calc, pressure_gpa=spec.pressure_gpa)
            if not (spec.energy_window[0] - 1.0 <= h_raw <= spec.energy_window[1] + 5.0):
                raw_valid = False
        except Exception:
            h_raw = float("inf")
            raw_valid = False
        raw_sg = get_spacegroup_info(raw_a)
        diff_raw_records.append(
            {
                "idx": idx,
                "valid": bool(raw_valid and np.isfinite(h_raw)),
                "h_pa": float(h_raw) if (raw_valid and np.isfinite(h_raw)) else None,
                "d_min": min_interatomic_distance(raw_a),
                "cum_time_s": diff_gen_time * (idx + 1) / len(diff_raw_atoms),
                "sg": raw_sg,
            }
        )

        rel_a, h_rel, nsteps, ok = relax_with_pressure(raw_a, oracle_calc, spec, fmax=0.05, steps=55)
        rel_elapsed = time.perf_counter() - t_drel0
        rel_sg = get_spacegroup_info(rel_a) if ok else None
        diff_rel_records.append(
            {
                "idx": idx,
                "valid": ok,
                "h_pa": h_rel if ok else None,
                "nsteps": nsteps,
                "cum_time_s": diff_gen_time + rel_elapsed,
                "sg": rel_sg,
            }
        )
        if ok:
            diff_rel_atoms_valid.append((rel_a, h_rel))

    diff_rel_time = time.perf_counter() - t_drel0

    # Compute unified reference ground-state enthalpy across ALL methods
    all_valid_h = (
        [r["h_pa"] for r in rss_records if r["valid"]]
        + [r["h_pa"] for r in eddp_verified_records if r["valid"]]
        + [r["h_pa"] for r in diff_rel_records if r["valid"]]
    )
    h_global_min = float(min(all_valid_h))

    # Count unique low-energy polymorphs within 0.10 eV/atom of global minimum
    rss_uniq = deduplicate_structures(rss_atoms_valid, h_ref=h_global_min, window_ev=0.10)
    eddp_uniq = deduplicate_structures(eddp_atoms_valid, h_ref=h_global_min, window_ev=0.10)
    diff_uniq = deduplicate_structures(diff_rel_atoms_valid, h_ref=h_global_min, window_ev=0.10)

    def _hit_rate(records, tol=0.05):
        valid = [r["h_pa"] for r in records if r["valid"] and r["h_pa"] is not None]
        if not valid:
            return 0.0
        return float(sum(1 for h in valid if h <= h_global_min + tol) / len(records))

    def _degradation_rate(records):
        sgs = [r["sg"] for r in records if r.get("sg") is not None]
        if not sgs:
            return 0.0, 0.0, 0.0
        deg = sum(1 for s in sgs if s["degraded"]) / len(sgs)
        high01 = sum(1 for s in sgs if s["sg_num_01"] > 2) / len(sgs)
        high001 = sum(1 for s in sgs if s["sg_num_001"] > 2) / len(sgs)
        return float(deg), float(high01), float(high001)

    d_raw_deg, d_raw_h01, d_raw_h001 = _degradation_rate(diff_raw_records)
    d_rel_deg, d_rel_h01, d_rel_h001 = _degradation_rate(diff_rel_records)
    rss_deg, rss_h01, rss_h001 = _degradation_rate(rss_records)
    eddp_deg, eddp_h01, eddp_h001 = _degradation_rate(eddp_verified_records)

    diff_raw_valid_h = [r["h_pa"] for r in diff_raw_records if r["valid"]]
    diff_rel_valid_h = [r["h_pa"] for r in diff_rel_records if r["valid"]]

    summary = {
        "system": spec.name,
        "formula": spec.formula,
        "pressure_gpa": spec.pressure_gpa,
        "n_base": n_base,
        "n_eddp_screen": n_eddp_screen,
        "n_eddp_verify": n_eddp_verify,
        "h_global_min_ev_at": h_global_min,
        "rss_mace": {
            "h_min": float(min(rss_h_vals)) if rss_h_vals else None,
            "hit_rate_50mev": _hit_rate(rss_records, 0.05),
            "unique_low_e_100mev": len(rss_uniq),
            "wall_time_s": rss_total_time,
            "sg_degrade_rate": rss_deg,
            "high_sym_01_rate": rss_h01,
            "high_sym_001_rate": rss_h001,
            "records": rss_records,
        },
        "rss_eddp": {
            "h_min": float(min(eddp_h_vals)) if eddp_h_vals else None,
            "hit_rate_50mev_top_k": _hit_rate(eddp_verified_records, 0.05),
            "unique_low_e_100mev": len(eddp_uniq),
            "al_time_s": al_time_charged,
            "screen_time_s": screen_time,
            "verify_time_s": verify_time,
            "wall_time_s": eddp_total_time,
            "sg_degrade_rate": eddp_deg,
            "high_sym_01_rate": eddp_h01,
            "high_sym_001_rate": eddp_h001,
            "al_meta": al_meta,
            "screen_calibration": screen_calibration,
            "prefix_best_h": eddp_prefix_best_h,
            "records": eddp_verified_records,
        },
        "diffusion_raw": {
            "h_min": float(min(diff_raw_valid_h)) if diff_raw_valid_h else None,
            "hit_rate_50mev": _hit_rate(diff_raw_records, 0.05),
            "wall_time_s": diff_gen_time,
            "sg_degrade_rate": d_raw_deg,
            "high_sym_01_rate": d_raw_h01,
            "high_sym_001_rate": d_raw_h001,
            "records": diff_raw_records,
        },
        "diffusion_relaxed": {
            "h_min": float(min(diff_rel_valid_h)) if diff_rel_valid_h else None,
            "hit_rate_50mev": _hit_rate(diff_rel_records, 0.05),
            "unique_low_e_100mev": len(diff_uniq),
            "gen_time_s": diff_gen_time,
            "relax_time_s": diff_rel_time,
            "wall_time_s": diff_gen_time + diff_rel_time,
            "sg_degrade_rate": d_rel_deg,
            "high_sym_01_rate": d_rel_h01,
            "high_sym_001_rate": d_rel_h001,
            "records": diff_rel_records,
        },
    }

    sys_file = out_dir / f"{spec.name}.json"
    sys_file.write_text(json.dumps(summary, indent=2))
    print(f"\n>>> Saved {spec.name} summary -> {sys_file}")
    print(
        f"    Global H_min = {h_global_min:.4f} eV/at | "
        f"RSS+MACE: {summary['rss_mace']['h_min']:.4f} ({summary['rss_mace']['unique_low_e_100mev']} uniq) | "
        f"RSS+EDDP: {summary['rss_eddp']['h_min']:.4f} ({summary['rss_eddp']['unique_low_e_100mev']} uniq) | "
        f"Diff(Raw): {summary['diffusion_raw']['h_min']:.4f} | "
        f"Diff+MACE: {summary['diffusion_relaxed']['h_min']:.4f} ({summary['diffusion_relaxed']['unique_low_e_100mev']} uniq)"
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", nargs="*", default=None, help="Subset of system names to run")
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    args = parser.parse_args()

    from mace.calculators import mace_mp

    out_dir = PROJECT_ROOT / "results" / "paper_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    diff_device = ("mps" if torch.backends.mps.is_available() else "cpu") if args.device == "auto" else args.device
    print(f"Unified Oracle: MACE-MP-0 (small, CPU float64) | Diffusion Device: {diff_device}")
    oracle_calc = mace_mp(model="small", device="cpu", default_dtype="float64")

    all_specs = build_system_specs()
    target_names = args.systems if args.systems else list(all_specs.keys())

    cached_diffusion: dict[str, tuple[list[Atoms], float]] = {}
    cached_eddps: dict[str, tuple[EDDPEnsemble, dict]] = {}
    master = {}

    t_all0 = time.perf_counter()
    for name in target_names:
        spec, cfg_dict = all_specs[name]
        master[name] = run_single_system(
            spec, cfg_dict, oracle_calc, diff_device, cached_diffusion, cached_eddps, out_dir
        )

    master_path = out_dir / "master_benchmark.json"
    if master_path.exists():
        existing = json.loads(master_path.read_text())
        existing.update(master)
        master = existing
    master_path.write_text(json.dumps(master, indent=2))
    print(f"\nALL SYSTEMS COMPLETE in {(time.perf_counter() - t_all0)/60.0:.2f} min -> {master_path}")


if __name__ == "__main__":
    main()
