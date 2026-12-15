# Materials Discovery and Crystal Structure Searching: Ephemeral Data-Derived Potentials (EDDP) vs. Diffusion Models

A reproducible, Apple Silicon–friendly benchmark comparing **physics-driven random structure searching with machine-learned interatomic potentials (MLIPs / EDDPs)** against **data-driven generative diffusion models** for inorganic crystal structure prediction (CSP).

Developed as a computational research project for the **University of Cambridge MPhil in Scientific Computing (ATOMISTIC 2026–27)** written assignment (*Materials Discovery and Structure Searching with Ephemeral Data Derived Potentials*, supervised by Dr. Peter I. C. Cooke).

> For the full methodology walkthrough, failure-mode diagnostics, and literature discussion, see [**ANALYSIS.md**](ANALYSIS.md).  
> For raw tabular data, see [**results/paper_bench/summary_table.csv**](results/paper_bench/summary_table.csv) and [**results/paper_bench/master_benchmark.json**](results/paper_bench/master_benchmark.json).

---

## Motivation

Generative diffusion models for crystals (such as CDVAE, DiffCSP, MatterGen, and Chemeleon) can sample plausible crystal structures in seconds, but they are trained almost exclusively on ambient-pressure (`0 GPa`) structural databases (e.g., Materials Project / Alexandria). Traditional physics-driven approaches such as *Ab Initio* Random Structure Searching (**AIRSS**) paired with lightweight, on-the-fly **Ephemeral Data-Derived Potentials (EDDPs)** require no pre-existing crystal database and optimize enthalpy ($H = E + PV$) directly under arbitrary thermodynamic conditions.

This repository systematically compares both paradigms under an identical energy/enthalpy evaluator (`MACE-MP-0`, CPU `float64`) across **five complementary test regimes**:

1. **In-Distribution Ambient Oxide** — $\mathrm{Ti}_2\mathrm{O}_4$ at `0 GPa` (polymorph competition: anatase, rutile, brookite-like phases).
2. **Out-of-Distribution High Pressure** — $\mathrm{Ti}_2\mathrm{O}_4$ at `30 GPa` (minimizing enthalpy $H = E + PV$ across high-pressure phase transitions).
3. **Small-Cell Covalent Carbon** — $\mathrm{C}_4$ at `0 GPa`.
4. **Zero-Shot Size Transferability** — $\mathrm{C}_{12}$ at `0 GPa` using an EDDP trained **only** on smaller $\mathrm{C}_4 + \mathrm{C}_8$ cells (zero additional training time).
5. **Complex Multicenter Covalent Bonding** — $\mathrm{B}_{12}$ at `0 GPa` (electron-deficient elemental boron).

---

## Methods Compared

| Pipeline | Sampling Strategy | Potential / Prior | Key Strength |
| :--- | :--- | :--- | :--- |
| **1. RSS + MACE-MP-0** | Symmetric random cells (`PyXtal`) | Pretrained universal MLIP (`MACE-MP-0`) | Unbiased exploration; robust at high pressure and complex bonding |
| **2. RSS + Active-Learning EDDP** | Symmetric random cells (`PyXtal`) | On-the-fly Pickard-style 2-body/3-body EDDP + Energy/Force Jacobian training + NNLS sparse ensemble ([`src/eddp_torch.py`](src/eddp_torch.py)) | Very fast screening (`0.22–0.33 s/struct`); pressure-native; zero-shot size transfer; built-in epistemic uncertainty |
| **3a. Chemeleon-DNG (Raw)** | Formula-conditioned diffusion (`alex_mp_20` checkpoint) | Learned crystal distribution prior (`0 GPa`) | Ultra-fast in-distribution sampling on known ambient prototypes |
| **3b. Chemeleon-DNG + MACE Relax** | Diffusion proposals + variable-cell `MACE-MP-0` relaxation | Learned prior + physical energy minimization | Combines diffusion priors with physical relaxation |

---

## Headline Results

All methods were evaluated on an **Apple MacBook Air M3 (16 GB unified memory, Python 3.12)** using `MACE-MP-0 (small, CPU float64)` as the unified ground-truth energy/enthalpy oracle ($N = 50\text{–}60$ proposals for direct RSS and diffusion; $N = 120\text{–}150$ screened candidates with top-25 oracle verification for EDDP).

| System | Method | Lowest $H_{\min}$ (eV/atom) | Hit Rate ($\le 50$ meV/at) | Unique Low-$E$ ($\le 100$ meV/at) | Wall Time (s) | SG Degrade (`0.1→0.01 Å`) | High-Sym Retention (`SG>2`, `0.1→0.01 Å`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ti2O4 (0 GPa)** | RSS + MACE-MP-0 | `-8.9360` | 6.7% | 1 | 84.3 | **10.2%** | 79.6% → 77.6% |
| | RSS + AL-EDDP *(150 screened)* | `-8.9360` *(prefix `-8.9753`)* | 8.0% | 1 | 191.1 *(42.7s screen)* | 28.0% | 84.0% → 76.0% |
| | Chemeleon-DNG (Raw) | `-8.9707` | **88.3%** | — | 45.1 | **98.3%** | 100.0% → 90.0% |
| | Chemeleon-DNG + MACE | **`-8.9713`** | **88.3%** | **4** | 61.4 | 78.3% | 100.0% → 96.7% |
| **Ti2O4 (30 GPa)** | RSS + MACE-MP-0 | `-7.0974` | 5.0% | 3 | 110.8 | 27.5% | 95.0% → 90.0% |
| | RSS + AL-EDDP *(150 screened)* | `-7.0697` | **8.0%** | **4** | 213.0 *(48.8s screen)* | **20.0%** | 96.0% → 88.0% |
| | Chemeleon-DNG (Raw) | `-6.9640` *(+143 meV worse)* | **0.0%** | — | 45.1 | **98.3%** | 100.0% → 90.0% |
| | Chemeleon-DNG + MACE | **`-7.1071`** | 5.0% | 3 | 79.3 | 51.7% | 96.7% → 96.7% |
| **C4 (0 GPa)** | RSS + MACE-MP-0 | `-9.0821` | 0.0% | 0 | 82.1 | **18.8%** | 93.8% → 93.8% |
| | RSS + AL-EDDP *(150 screened)* | **`-9.2206`** | 8.0% | 3 | 169.0 *(34.8s screen)* | 21.7% | 91.3% → 82.6% |
| | Chemeleon-DNG (Raw) | `-9.2194` | 25.0% | — | 31.3 | **59.6%** | 59.6% → 35.1% |
| | Chemeleon-DNG + MACE | **`-9.2211`** | **45.0%** | **9** | 53.8 | 48.1% | 96.3% → 81.5% |
| **C12 (Transfer)** | RSS + MACE-MP-0 | `-8.2966` | 0.0% | 0 | 190.1 | 25.0% | 87.5% → 87.5% |
| | RSS + AL-EDDP *(zero-shot, 120)* | `-8.5168` *(+220 meV vs RSS)* | 0.0% | 0 | **102.2** *(0s AL)* | **16.7%** | 79.2% → 79.2% |
| | Chemeleon-DNG (Raw) | `-7.9927` *(+1.05 eV worse)* | 0.0% | — | 129.7 | **51.1%** | 55.3% → 19.1% |
| | Chemeleon-DNG + MACE | **`-9.0436`** | 2.0% | 1 | 269.0 | 0.0% | 0.0% → 0.0% |
| **B12 (0 GPa)** | RSS + MACE-MP-0 | **`-7.0033`** | **4.0%** | **2** | 169.9 | **9.5%** | 92.9% → 92.9% |
| | RSS + AL-EDDP *(120 screened)* | `-6.1990` | 0.0% | 0 | 272.4 | 25.0% | 80.0% → 80.0% |
| | Chemeleon-DNG (Raw) | `-5.7892` *(+1.21 eV worse)* | 0.0% | — | 124.1 | **40.0%** | 38.0% → **0.0%** |
| | Chemeleon-DNG + MACE | `-6.4815` *(+522 meV worse)* | 0.0% | 0 | 327.6 | 20.4% | 26.5% → 8.2% |

---

## Visual Summary

### 1. Discovery Convergence Across All 5 Systems
![Discovery Convergence Curves](results/figures/fig1_convergence_curves.png)

### 2. Wall-Clock Cost Decomposition vs. Low-Energy Hit Rate & Polymorph Diversity
![Time vs Hit Rate](results/figures/fig2_time_vs_hitrate.png)

### 3. Crystallographic Symmetry Sensitivity (`symprec`: `0.1 Å` → `0.01 Å`)
![Symmetry Degradation](results/figures/fig3_symprec_degradation.png)

### 4. Multi-Round Active-Learning EDDP Convergence & Uncertainty Calibration
![Active Learning and Uncertainty](results/figures/fig4_eddp_al_and_uncertainty.png)

---

## Key Takeaways

1. **In-Distribution vs. Out-of-Distribution Crossover**: Diffusion (`Chemeleon-DNG`) dominates on well-represented ambient prototypes ($\mathrm{Ti}_2\mathrm{O}_4$ at `0 GPa`: 88.3% hit rate; $\mathrm{C}_4$: 45.0%), but degrades sharply when moving out of distribution — trailing by **143 meV/atom** raw at `30 GPa`, **1.05 eV/atom** raw on $\mathrm{C}_{12}$, and failing completely on multicenter boron ($\mathrm{B}_{12}$: **1.21 eV/atom** worse raw, and still **522 meV/atom** worse even after full `MACE-MP-0` relaxation).
2. **Diffusion Acts as a *Learned `buildcell`*, Not a Standalone Predictor**: Tightening crystallographic tolerance (`symprec` from `0.1` to `0.01 Å`) degrades **40%–98%** of raw diffusion structures (dropping average non-triclinic retention from **70.6% to 46.8%**, and to **0.0%** on $\mathrm{B}_{12}$). Accurate energies and symmetries still depend heavily on post-generation MLIP relaxation, whose runtime exceeds diffusion sampling itself on 12-atom cells.
3. **High-Throughput Screening & Zero-Shot Size Transfer with EDDPs**: Once trained on small cells ($\mathrm{C}_4 + \mathrm{C}_8$), our lightweight EDDP screens 120–150 random structures in **35–49 s** (`0.22–0.33 s/struct`), discovers **4 unique low-energy phases** at `30 GPa` (highest among all methods), and transfers zero-shot to $\mathrm{C}_{12}$ in **102.2 s** total wall-clock time (**2.6× faster** than `Diffusion + MACE` and **220 meV/atom lower** than `RSS + MACE`).
4. **Honest Limitations & Epistemic Uncertainty**: Across 173 out-of-sample structures, NNLS ensemble standard deviation correlates positively with true energy error (overall Spearman $\rho = 0.36$, up to $\rho = 0.85$ on carbon). At the same time, $\mathrm{B}_{12}$ clearly illustrates the physical boundary of compact 2-body/3-body polynomial EDDPs trained on small ~250-structure pools for electron-deficient icosahedral bonding.

---

## Repository Structure

```text
eddp-diffusion-csp/
├── README.md                              # Executive overview and visual summary
├── ANALYSIS.md                            # Complete technical analysis & discussion
├── requirements.txt                       # Frozen Apple Silicon Python 3.12 dependencies
├── run_paper_benchmark.py                 # Full 5-system automated benchmark runner
├── src/
│   ├── eddp_torch.py                      # Vectorized differentiable Pickard EDDP + Jacobian forces + NNLS
│   ├── active_learning.py                 # Multi-round active learning loop & symmetry/dedup utilities
│   └── plotting.py                        # 300 DPI PNG + vector PDF publication figure generator
├── demos/
│   ├── 01_test_mace_airsspy.py            # Sanity check: airsspy, PyXtal, and MACE-MP-0 (CPU vs MPS note)
│   ├── 02_test_chemeleon_csp.py           # Sanity check: Chemeleon-DNG CSP + symprec test
│   ├── 03_mvp_eddp_vs_diffusion.py        # Fast Ti2O4 closed-loop MVP (0 GPa & 30 GPa)
│   └── 04_verify_al_eddp.py               # Active-learning EDDP accuracy verification script
└── results/
    ├── mvp_benchmark_summary.json         # MVP benchmark summary
    ├── paper_bench/
    │   ├── summary_table.csv              # Clean tabular summary across all 5 systems
    │   ├── master_benchmark.json          # Full per-sample JSON dataset
    │   ├── {Ti2O4_0GPa,Ti2O4_30GPa,C4_0GPa,C12_0GPa_Transfer,B12_0GPa}.json
    │   └── chemeleon_cifs_*/              # Generated CIF files & gzipped pymatgen structures
    └── figures/                           # Publication-ready PNG (300 DPI) and vector PDF figures
```

---

## Quick Start & Reproducibility (macOS Apple Silicon / Python 3.12)

```bash
git clone https://github.com/hujiarui20030202-hu/eddp-diffusion-csp.git
cd eddp-diffusion-csp

# 1. Create an isolated Python 3.12 virtual environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Regenerate all 4 figures immediately from the included benchmark data
python src/plotting.py

# 3. Run the fast MVP demo (~2 min on M3)
python demos/03_mvp_eddp_vs_diffusion.py

# 4. Reproduce the full 5-system paper benchmark (checkpoints download automatically on first run)
python run_paper_benchmark.py
```

*Apple Silicon notes*: For small CSP unit cells (4–12 atoms), `MACE-MP-0` is fastest and numerically exact on `device="cpu", default_dtype="float64"` (avoiding PyTorch MPS's lack of `float64` support when loading checkpoints). `Chemeleon-DNG` runs natively on both Apple Silicon `mps` (~50 it/s) and `cpu` (~27–30 it/s).
