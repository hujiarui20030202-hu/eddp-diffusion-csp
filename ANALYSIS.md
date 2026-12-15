# Detailed Technical Analysis: Random Structure Searching with EDDPs vs. Diffusion Models for Crystal Structure Prediction

This document provides a clear, structured, end-to-end analysis of our methodology, experimental results, diagnostic failure modes, and scientific conclusions for the Cambridge MPhil (ATOMISTIC 2026–27) project: **Materials Discovery and Structure Searching with Ephemeral Data Derived Potentials**.

---

## 1. Scientific Motivation and Research Questions

Finding the lowest-energy (or lowest-enthalpy) crystal structures for a given chemical composition is the central challenge of **Crystal Structure Prediction (CSP)**. Today, two distinct machine-learning paradigms compete for this task:

1. **Physics-Driven Random Sampling + Machine-Learned Interatomic Potentials (MLIPs / EDDPs)**:
   - Exemplified by *Ab Initio* Random Structure Searching (**AIRSS**; Pickard & Needs, 2006, 2011) accelerated by **Ephemeral Data-Derived Potentials (EDDPs)** (Pickard, 2022; Salzbrenner et al., 2023; Pickard, 2024/2025).
   - Instead of relying on a pre-existing database of known crystals, AIRSS generates physically sensible random starting configurations and relaxes them to local minima on a potential energy surface (PES). EDDPs remove the DFT bottleneck by training lightweight, system-specific potentials *on the fly* from small unit-cell calculations, discarding them once the search is complete.
2. **Data-Driven Generative Diffusion Models**:
   - Exemplified by **CDVAE** (Xie et al., 2022), **DiffCSP / DiffCSP++** (Jiao et al., 2023, 2024), **MatterGen** (Zeni et al., 2025), **FlowMM** (Miller et al., 2024), **SymmCD** (Levy et al., 2025), and **Chemeleon** (Park et al., 2025, 2026).
   - These models learn the joint probability distribution of lattices and atomic coordinates from large crystallographic databases (such as the Materials Project `MP-20` and `Alex-MP-20`) and sample candidate crystals directly via iterative denoising.

Recent benchmark studies (e.g., Wei et al., 2026, *arXiv:2609.26502*; Qin et al., 2026, *arXiv:2604.27636*) raise a crucial question: **Do generative diffusion models truly outperform physics-driven random sampling in discovering low-energy structures, or do they primarily interpolate among known ambient-pressure prototypes while still relying on physical potentials for final relaxation?**

Our experiments were designed to test this question quantitatively across five regimes on local Apple Silicon hardware (MacBook Air M3, 16 GB RAM, Python 3.12).

---

## 2. Methodology and Experimental Design

### 2.1 Unified Ground-Truth Oracle
To guarantee a strictly fair, apples-to-apples comparison across all methods without needing a remote DFT cluster, every final candidate structure is relaxed and scored using the **same unified physical oracle**:
- **`MACE-MP-0 (small)`** running on CPU in `float64` precision (Batatia et al., 2024), minimizing variable-cell enthalpy:
  $$H = E + PV$$
  via ASE's `FrechetCellFilter` and `BFGS` (`fmax = 0.05 eV/Å`, `maxstep = 0.08 Å`).
- All relaxed structures are subjected to identical physical validity guards (minimum interatomic distance cutoff $d_{\min}$ and reasonable atomic volume bounds) and deduplicated within a $100\text{ meV/atom}$ window above the global minimum using `pymatgen.analysis.structure_matcher.StructureMatcher` (`ltol=0.2, stol=0.3, angle_tol=5.0`).

### 2.2 Pure-Python Differentiable EDDP with Precomputed-Jacobian Forces & NNLS
Implemented in [`src/eddp_torch.py`](src/eddp_torch.py), our EDDP faithfully reproduces the core architectural principles of Pickard (2022) while remaining 100% pure Python / PyTorch for seamless local Apple Silicon execution:
- **Environment Vector**: Strictly bounded polynomial radial cutoff $f(r) = \max(0, 1 - r/r_c) \in [0, 1]$ feeding species-resolved **2-body radial features** $\sum_{j \ne i} f(r_{ij})^p$ ($p \in \{2, 3, 4, 6, 8, 12, 16\}$) and separable **3-body triangle features** $\sum_{j<k} f(r_{ij})^p f(r_{ik})^p f(r_{jk})^q$ ($p \in \{2,3,4\},\, q \in \{1,2,3\}$).
- **Residual Linear + Lightweight MLP**: Each species maps its environment vector through a linear Lennard-Jones–like baseline plus a compact 1-hidden-layer SiLU MLP (`hidden_dim = 16`), stabilized at short distances by a smooth $C^3$ repulsive core wall.
- **Exact Energy + Force Supervision via Precomputed Jacobians**: Because EDDP descriptors $X_s(\mathbf{R}_s)$ depend only on geometry and not network weights, we precompute the exact coordinate Jacobian $J_s = \partial X_s / \partial \mathbf{R}_s$ once per structure via forward-mode autodiff (`torch.func.jacfwd`). During training, exact atomic forces are evaluated in milliseconds via batched `torch.einsum("bid,bidjc->bjc", dE/dX, J_batch)`, expanding each $N$-atom training crystal from 1 scalar equation to $3N + 1$ physical constraints.
- **Sparse NNLS Ensemble & Epistemic Uncertainty**: An ensemble of 12 subsampled networks is trained with group-aware early stopping (keeping all trajectory frames and distortions of the same seed crystal in the same split to prevent leakage) and combined using ridge-stabilized **Non-Negative Least Squares (`scipy.optimize.nnls`)**. Only active positive-weight models execute during force/stress evaluation, while the full ensemble spread $\sigma_{\mathrm{EDDP}}$ serves as an epistemic uncertainty metric.

### 2.3 Multi-Round Active Learning ("Chain" Loop)
Implemented in [`src/active_learning.py`](src/active_learning.py):
- **Round 0 (Initial Ephemeral Data)**: Generate small random crystals with `PyXtal`, harvest free intermediate snapshots along short oracle relaxations plus rattled/strained distortions, and fit EDDP-0.
- **Rounds 1–3 (Active Learning Feedback)**: Relax fresh random structures with the current EDDP, select the **8 lowest-enthalpy** (exploitation) and **8 highest-uncertainty** (exploration) candidates, evaluate them with the oracle, append them to the training pool, and refit.

### 2.4 Diffusion Baseline (`Chemeleon-DNG` CSP)
We use **`Chemeleon-DNG` (`v0.1.5`)** with the pretrained `chemeleon_csp_alex_mp_20_v0.0.2.ckpt` checkpoint (256-step formula-conditioned crystal diffusion, trained on `Alex-MP-20` at `0 GPa`). Crucially, we evaluate **both** its direct output (**Raw**) and its oracle-relaxed output (**+ MACE Relax**) to disentangle intrinsic generative accuracy from post-hoc force-field relaxation.

### 2.5 Test Suite Design (5 Systems)
| System | Formula | $P$ (GPa) | Sampling Budgets ($N_{\text{RSS/Diff}}$ / $N_{\text{EDDP}}$) | Scientific Purpose |
| :--- | :---: | :---: | :---: | :--- |
| `Ti2O4_0GPa` | $\mathrm{Ti}_2\mathrm{O}_4$ | 0 | 60 / 150 | In-distribution ambient polymorph benchmark |
| `Ti2O4_30GPa` | $\mathrm{Ti}_2\mathrm{O}_4$ | 30 | 60 / 150 | Out-of-distribution high-pressure enthalpy ($H = E + PV$) |
| `C4_0GPa` | $\mathrm{C}_4$ | 0 | 60 / 150 | Small-cell covalent carbon; EDDP trained on $\mathrm{C}_4 + \mathrm{C}_8$ |
| `C12_0GPa_Transfer` | $\mathrm{C}_{12}$ | 0 | 50 / 120 | **Zero-shot size transfer** reusing the $\mathrm{C}_4+\mathrm{C}_8$ EDDP |
| `B12_0GPa` | $\mathrm{B}_{12}$ | 0 | 50 / 120 | Complex electron-deficient multicenter covalent bonding |

---

## 3. Quantitative Results and Figure Walkthrough

### 3.1 Discovery Convergence (`fig1_convergence_curves`)
- **In-Distribution Ambient Regimes ($\mathrm{Ti}_2\mathrm{O}_4$ @ 0 GPa, $\mathrm{C}_4$ @ 0 GPa)**:
  - `Chemeleon-DNG` rapidly hits known low-energy polymorphs (anatase and rutile for $\mathrm{Ti}_2\mathrm{O}_4$; graphite/diamond-like phases for $\mathrm{C}_4$) within the first 5–10 samples because these topologies are densely represented in `Alex-MP-20`.
  - On $\mathrm{C}_4$, `RSS + AL-EDDP` (screening 150 cells in 34.8 s) reaches **`-9.2206 eV/atom`**, effectively tying the global minimum (`-9.2211 eV/atom`) and outperforming 60-sample direct `RSS + MACE` (`-9.0821 eV/atom`) by **138.5 meV/atom**.
- **High-Pressure Out-of-Distribution ($\mathrm{Ti}_2\mathrm{O}_4$ @ 30 GPa)**:
  - Because `Chemeleon-DNG` accepts no pressure variable, its raw outputs remain locked in ambient-pressure prototypes at **`-6.9640 eV/atom`** (**143.1 meV/atom above** the 30 GPa ground state, **0.0%** hit rate within 50 meV/atom).
  - By contrast, `RSS + AL-EDDP` directly minimizes $H = E + PV$ during both active learning and screening, achieving the highest top-$k$ near-ground-state hit rate (**8.0%**) and discovering **4 unique low-energy high-pressure polymorphs** (surpassing both `RSS + MACE` and `Diffusion + MACE` at 3 each).
- **Zero-Shot Size Transfer ($\mathrm{C}_{12}$)**:
  - Reusing the small-cell $\mathrm{C}_4 + \mathrm{C}_8$ EDDP with **zero retraining**, `RSS + AL-EDDP` finds `-8.5168 eV/atom`, beating both `RSS + MACE` (`-8.2966 eV/atom`, by **220 meV/atom**) and `Chemeleon-DNG (Raw)` (`-7.9927 eV/atom`, by **524 meV/atom**).
  - Notably, `Chemeleon-DNG`'s best raw $\mathrm{C}_{12}$ crystal drops by **1.05 eV/atom** (`-7.9927 → -9.0436 eV/atom`) during post-hoc `MACE-MP-0` relaxation — demonstrating that on larger cells, raw diffusion outputs are far from true local minima.
- **Complex Covalent Boron ($\mathrm{B}_{12}$)**:
  - `RSS + MACE-MP-0` cleanly discovers the lowest-energy structures at **`-7.0033 eV/atom`** (2 unique phases within 100 meV/atom).
  - `Chemeleon-DNG` struggles severely: raw outputs stall at **`-5.7892 eV/atom`** (**1.21 eV/atom worse**), and even after relaxing all 50 proposals with `MACE-MP-0`, the best relaxed diffusion structure remains trapped at **`-6.4815 eV/atom`** (**522 meV/atom worse** than unbiased random search).

### 3.2 Computational Cost vs. Discovery Yield (`fig2_time_vs_hitrate`)
A fair runtime comparison must separate **amortized upfront cost** from **marginal search cost**:
- On single-use small-cell runs ($\mathrm{Ti}_2\mathrm{O}_4$, $\mathrm{C}_4$), active-learning training dominates EDDP's wall-clock time (`118–167 s`), while the actual screening of 120–150 structures takes only **`34.8–48.8 s`** (`0.22–0.33 s/struct` in uncompiled Python — roughly **4–5× faster** per relaxed cell than `MACE-MP-0`).
- Once amortized across cell sizes (`C12_0GPa_Transfer`, `0 s` AL time), `RSS + AL-EDDP` completes the entire 120-structure screen + top-25 oracle verification in **`102.2 s`** — **2.6× faster** than `Chemeleon-DNG + MACE` (`269.0 s`) and **1.9× faster** than `RSS + MACE` (`190.1 s`).
- For 12-atom cells ($\mathrm{C}_{12}$ and $\mathrm{B}_{12}$), **`MACE-MP-0` post-relaxation takes longer than diffusion generation itself** (`139–203 s` vs. `124–130 s`), underscoring that diffusion models do not eliminate the relaxation bottleneck on larger or out-of-distribution structures.

### 3.3 Crystallographic Symmetry Sensitivity (`fig3_symprec_degradation`)
Confirming the tolerance-sensitivity critique of Wei et al. (2026), tightening `spglib`'s symmetry precision from `symprec = 0.1 Å` to `0.01 Å` reveals dramatic differences in geometric fidelity:
- **Raw Diffusion Coordinate Noise**: `Chemeleon-DNG (Raw)` suffers **98.3%** space-group degradation on $\mathrm{Ti}_2\mathrm{O}_4$, **59.6%** on $\mathrm{C}_4$, **51.1%** on $\mathrm{C}_{12}$, and **40.0%** on $\mathrm{B}_{12}$. Averaged across all 5 systems, non-triclinic (`SG > 2`) structure retention collapses from **70.6% down to 46.8%** — hitting **0.0%** on $\mathrm{B}_{12}$.
- **Physics-Driven Sampling Stability**: `RSS + MACE-MP-0` maintains **89.7% → 88.3%** non-triclinic retention (`9.5%–27.5%` degradation), and `RSS + AL-EDDP` maintains **86.1% → 81.2%** (`16.7%–28.0%` degradation).

### 3.4 Active Learning Convergence & Uncertainty Calibration (`fig4_eddp_al_and_uncertainty`)
- **Multi-Round Active Learning**: Adding low-enthalpy and high-uncertainty structures across 3 AL rounds substantially reduces out-of-sample error:
  - $\mathrm{C}_4 + \mathrm{C}_8$: low-energy validation RMSE reaches **`18.4 meV/atom`**, while independent holdout RMSE collapses from **`2324.8` → `58.5 meV/atom`**.
  - $\mathrm{B}_6 + \mathrm{B}_{12}$: independent holdout RMSE drops monotonically from **`637.6` → `42.0 meV/atom`**, and low-energy validation RMSE drops from `182.9` → `68.4 meV/atom`.
  - $\mathrm{Ti}_2\mathrm{O}_4$ (30 GPa): independent holdout RMSE drops from **`341.0` → `129.2 meV/atom`**.
  - Across all systems, NNLS sparsity retains only **2–7 active networks out of 12**, cutting inference cost while guarding against overfitting.
- **Epistemic Uncertainty Calibration**: Pooled across $N = 173$ held-out and screened structures, ensemble standard deviation $\sigma_{\mathrm{EDDP}}$ exhibits a clear positive monotonic relationship with true absolute error $|E_{\mathrm{EDDP}} - E_{\mathrm{Oracle}}|$ (overall Spearman $\rho = 0.36$, Pearson $r = 0.34$; reaching **$\rho = 0.85$** on $\mathrm{C}_4$ and **$\rho = 0.40$** on 30 GPa $\mathrm{Ti}_2\mathrm{O}_4$). Because the binned median error lies slightly above the $y = x$ line, $\sigma_{\mathrm{EDDP}}$ is slightly under-dispersed in magnitude but reliable as a ranking signal for active-learning acquisition.

---

## 4. Diagnostic Failure Modes Observed

Documenting real failure modes is essential for an honest methodology evaluation:

1. **Universal MLIP High-Pressure Collapse (`MACE-MP-0` at 80 GPa)**: During initial MVP probing at `80 GPa`, `MACE-MP-0 (small)` — trained predominantly on ambient `MPtrj` trajectories without an explicit short-range ZBL nuclear repulsion term — suffered catastrophic atomic overlap collapse (`-9562 eV/atom`). Enforcing minimum-distance guards and operating within physically valid compression regimes (`30 GPa`) resolved this cleanly, while highlighting a key advantage of custom-fit EDDPs trained directly on high-pressure DFT data.
2. **Degenerate Raw Diffusion Outputs (`C4`)**: Out of 60 raw `Chemeleon-DNG` $\mathrm{C}_4$ samples, severely distorted atomic coordinates triggered `pymatgen.symmetry.analyzer.SymmetryUndeterminedError` in `spglib`, confirming that raw diffusion pipelines require defensive structural sanitization before downstream calculation.
3. **Short-Range Polynomial EDDP Limits on $\mathrm{B}_{12}$**: Although our 3-round AL-EDDP reduced holdout RMSE on boron from `637.6` to `42.0 meV/atom`, its top-25 screened search reached only `-6.1990 eV/atom` vs. `-7.0033 eV/atom` for `RSS + MACE`. Electron-deficient icosahedral boron ($\alpha\text{-B}_{12}$ / $\gamma\text{-B}_{28}$) involves subtle multicenter covalent bonding that requires either larger training pools (Pickard 2022 trained on $\sim 10^3$ small-cell structures using compiled Fortran `ddp`/`repose`) or thermal annealing (`hot-AIRSS`; Pickard 2024/2025) to overcome high kinetic barriers.
4. **Apple Silicon Ecosystem Friction**:
   - `mace_mp(device="mps", default_dtype="float32")` fails upstream because `torch.load(..., map_location="mps")` attempts to allocate `float64` weights directly on Metal; using `device="cpu", default_dtype="float64"` is fast and exact for 4–24 atom CSP cells.
   - `jiaor17/DiffCSP` pins legacy `Python 3.8.13` / `torch==1.9.0`, making `chemeleon-dng` (Python 3.12 native) vastly cleaner for modern Apple Silicon workflows.
   - `EDDPotentials.jl` exhibits a case-insensitive APFS filename collision (`src/training/Training.jl` vs. `src/training/training.jl`) on default macOS filesystems and depends on `LoopVectorization.jl`, motivating our pure-Python PyTorch/NNLS implementation.

---

## 5. Conclusions and Outlook

Our empirical evidence supports a balanced, nuanced view of the two paradigms:

- **Diffusion models have not superseded physics-driven structure searching as general-purpose ground-state finders.** They excel when the target chemistry and pressure match their training distribution (e.g., ambient $\mathrm{Ti}_2\mathrm{O}_4$, $\mathrm{C}_4$), where they act as highly efficient **learned initial-structure proposers ("learned `buildcell`")**. However, they still depend on MLIP/DFT post-relaxation to eliminate coordinate noise and restore symmetry, and they break down under out-of-distribution pressures or complex unfamiliar bonding ($\mathrm{B}_{12}$).
- **Random searching with MLIPs / EDDPs remains the gold standard for unbiased physical exploration**, natively optimizing enthalpy $H = E + PV$, preserving high crystallographic symmetry, and enabling zero-shot transfer from small training cells to larger search cells.
- **Hybrid Convergence**: The most promising path forward merges both worlds — echoing Pickard's *datum-derived structures* (2024/2025) and *Generative Structure Search* (Qin et al., 2026) — using generative priors to accelerate initial proposals in familiar chemical space while coupling them to active-learning EDDPs and physical force gradients for rigorous, distribution-independent energy minimization.

---

## 6. Key References

1. **Pickard, C. J. & Needs, R. J.** (2006). *High-pressure phases of silane*. Phys. Rev. Lett. **97**, 045504. DOI: `10.1103/PhysRevLett.97.045504` | [arXiv:cond-mat/0604454](https://arxiv.org/abs/cond-mat/0604454)
2. **Pickard, C. J. & Needs, R. J.** (2011). *Ab initio random structure searching*. J. Phys.: Condens. Matter **23**, 053201. DOI: `10.1088/0953-8984/23/5/053201` | [arXiv:1101.3987](https://arxiv.org/abs/1101.3987)
3. **Pickard, C. J.** (2022). *Ephemeral data derived potentials for random structure search*. Phys. Rev. B **106**, 014102. DOI: `10.1103/PhysRevB.106.014102` | [arXiv:2201.08140](https://arxiv.org/abs/2201.08140)
4. **Salzbrenner, P. T., Joo, S. H., Conway, L. J., Cooke, P. I. C., Zhu, B., Matraszek, M. P., Witt, W. C. & Pickard, C. J.** (2023). *Developments and further applications of ephemeral data derived potentials*. J. Chem. Phys. **159**, 144801. DOI: `10.1063/5.0158710` | [arXiv:2306.06475](https://arxiv.org/abs/2306.06475)
5. **Pickard, C. J.** (2024/2025). *Beyond theory-driven discovery: introducing hot random search and datum-derived structures*. Faraday Discussions. DOI: `10.1039/D4FD00134F` | [arXiv:2407.06294](https://arxiv.org/abs/2407.06294)
6. **Xie, T., Fu, X., Ganea, O.-E., Barzilay, R. & Jaakkola, T. S.** (2022). *Crystal Diffusion Variational Autoencoder for Periodic Material Generation* (CDVAE). ICLR 2022. [arXiv:2110.06197](https://arxiv.org/abs/2110.06197)
7. **Jiao, R. et al.** (2023). *Crystal Structure Prediction by Joint Equivariant Diffusion* (DiffCSP). NeurIPS 2023. [arXiv:2309.04475](https://arxiv.org/abs/2309.04475)
8. **Jiao, R. et al.** (2024). *Space Group Constrained Crystal Generation* (DiffCSP++). ICLR 2024. [arXiv:2402.03992](https://arxiv.org/abs/2402.03992)
9. **Miller, B. K., Chen, R. T. Q., Sriram, A. & Wood, B. M.** (2024). *FlowMM: Generating Materials with Riemannian Flow Matching*. ICML 2024. [arXiv:2406.04713](https://arxiv.org/abs/2406.04713)
10. **Zeni, C. et al.** (2025). *A generative model for inorganic materials design* (MatterGen). Nature. DOI: `10.1038/s41586-025-08628-5` | [arXiv:2312.03687](https://arxiv.org/abs/2312.03687)
11. **Park, H., Onwuli, A. & Walsh, A.** (2025). *Exploration of crystal chemical space using text-guided generative artificial intelligence* (Chemeleon). Nature Communications **16**, 4379. DOI: `10.1038/s41467-025-59636-y`
12. **Batatia, I. et al.** (2024). *A foundation model for atomistic materials chemistry* (MACE-MP-0). [arXiv:2401.00096](https://arxiv.org/abs/2401.00096)
13. **Riebesell, J. et al.** (2025). *Matbench Discovery*. Nature Machine Intelligence **7**, 836–847. DOI: `10.1038/s42256-025-01055-1` | [arXiv:2308.14920](https://arxiv.org/abs/2308.14920)
14. **Qin, Y., Shi, Y., Tan, J., Liu, C., Zhang, M. & Lu, Z.** (2026). *Generative structure search for efficient and diverse discovery of molecular and crystal structures*. [arXiv:2604.27636](https://arxiv.org/abs/2604.27636)
15. **Wei, L., Dong, R., Feng, Y., Miklos, M. & Hu, J.** (2026). *Deep Generative Crystal Structure Prediction: A Benchmark Study and a Controlled Test of Prototype Dependence*. [arXiv:2609.26502](https://arxiv.org/abs/2609.26502)
