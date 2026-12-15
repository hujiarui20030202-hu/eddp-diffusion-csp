"""Step 2 Verification: Check multi-round Active Learning EDDP accuracy (<20 meV/atom target) and speed."""

import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from mace.calculators import mace_mp
from src.active_learning import SystemSpec, train_eddp_active_learning


def main():
    calc = mace_mp(model="small", device="cpu", default_dtype="float64")

    test_specs = [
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
            vol_factor=1.0,
        ),
        SystemSpec(
            name="C_size_transfer_C4C8_to_C12",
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
    ]

    for spec in test_specs:
        print(f"\n=== Verifying Active-Learning EDDP on {spec.name} ===")
        _, meta = train_eddp_active_learning(
            calc,
            spec,
            n_init_seeds=24,
            n_al_rounds=3,
            n_explore_per_round=24,
            n_select_low_e=8,
            n_select_high_u=8,
            seed=42,
        )
        print(
            f"Summary {spec.name}: total_time={meta['total_al_time_s']:.1f}s | "
            f"val_RMSE={meta['final_val_rmse_mev']:.1f} meV/at | holdout_RMSE={meta['final_holdout_rmse_mev']:.1f} meV/at"
        )


if __name__ == "__main__":
    main()
