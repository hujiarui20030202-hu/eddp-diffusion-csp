"""Publication-grade, vectorized PyTorch + NNLS implementation of Pickard's Ephemeral Data-Derived Potential (EDDP).

Features:
1. Well-conditioned, strictly bounded [0, 1] polynomial cutoff f(r) = (1 - r / r_c) for r < r_c:
     - 2-body radial descriptors: sum_j f(r_ij)^p (C^1 smooth for p >= 2)
     - 3-body separable triangle descriptors: sum_{j<k} f(r_ij)^p * f(r_ik)^p * f(r_jk)^q
2. Residual Linear + lightweight per-species SiLU MLP architecture.
3. Exact Energy + Force supervision via precomputed feature Jacobians J_s = dX_s / dR_s:
     F_pred = -einsum('id,idjc->jc', dE/dX, J_s)
   giving 3N+1 physical equations per crystal at millisecond training cost on Apple Silicon CPU.
4. Sparse ensemble weighting via Non-Negative Least Squares (scipy.optimize.nnls) + full-ensemble epistemic uncertainty.
5. Differentiable ASE Calculator with exact autograd energy, forces, and virial stress.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import primitive_neighbor_list
from scipy.optimize import nnls


@dataclass
class EDDPConfig:
    species: tuple[str, ...]
    rcut2: float = 5.5
    rcut3: float = 3.8
    p2: tuple[int, ...] = (2, 3, 4, 6, 8, 12, 16)
    p3: tuple[int, ...] = (2, 3, 4)
    q3: tuple[int, ...] = (1, 2, 3)
    hidden_dim: int = 16
    n_ensemble: int = 12
    adam_epochs: int = 500
    lr: float = 1.5e-2
    weight_decay: float = 5e-4
    force_weight: float = 0.02
    energy_weight_scale: float = 0.6
    r_rep: float = 1.35
    rep_strength: float = 150.0
    seed: int = 42


def _species_pair_index(species: tuple[str, ...]) -> tuple[dict[str, int], dict[tuple[int, int], int]]:
    sp_to_idx = {s: i for i, s in enumerate(species)}
    n = len(species)
    pair_to_idx: dict[tuple[int, int], int] = {}
    k = 0
    for i in range(n):
        for j in range(i, n):
            pair_to_idx[(i, j)] = k
            pair_to_idx[(j, i)] = k
            k += 1
    return sp_to_idx, pair_to_idx


def _precompute_triplets(
    n_atoms: int,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    dist_np: np.ndarray,
    sp_idx_np: np.ndarray,
    pair_to_idx: dict[tuple[int, int], int],
    rcut3: float,
):
    mask3 = np.nonzero(dist_np < rcut3)[0]
    if len(mask3) < 2:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty

    i3 = i_idx[mask3]
    sp_j3 = sp_idx_np[j_idx[mask3]]
    order = np.argsort(i3, kind="mergesort")
    mask3_sorted = mask3[order]
    i3_sorted = i3[order]
    sp_j3_sorted = sp_j3[order]

    centers, start_idx, counts = np.unique(i3_sorted, return_index=True, return_counts=True)
    tri_c, tri_ea, tri_eb, tri_ch = [], [], [], []
    for c, s0, cnt in zip(centers, start_idx, counts):
        if cnt < 2:
            continue
        a_rel, b_rel = np.triu_indices(cnt, k=1)
        ea = mask3_sorted[s0 + a_rel]
        eb = mask3_sorted[s0 + b_rel]
        sa = sp_j3_sorted[s0 + a_rel]
        sb = sp_j3_sorted[s0 + b_rel]
        ch = np.fromiter((pair_to_idx[(int(x), int(y))] for x, y in zip(sa, sb)), dtype=np.int64, count=len(sa))
        tri_c.append(np.full(len(ea), c, dtype=np.int64))
        tri_ea.append(ea)
        tri_eb.append(eb)
        tri_ch.append(ch)

    if not tri_ea:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    return np.concatenate(tri_c), np.concatenate(tri_ea), np.concatenate(tri_eb), np.concatenate(tri_ch)


def compute_eddp_features_torch(
    positions: torch.Tensor,
    cell: torch.Tensor,
    species_idx: torch.Tensor,
    i_idx: np.ndarray,
    j_idx: np.ndarray,
    shifts: np.ndarray,
    cfg: EDDPConfig,
    triplets: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute vectorized differentiable per-atom EDDP environment vectors (N_atoms, D) with f(r) in [0, 1]."""
    n_atoms = positions.shape[0]
    n_sp = len(cfg.species)
    _, pair_to_idx = _species_pair_index(cfg.species)
    n_pairs = n_sp * (n_sp + 1) // 2

    n_p2 = len(cfg.p2)
    n_pq = len(cfg.p3) * len(cfg.q3)
    n_feat2 = n_sp * n_p2
    n_feat3 = n_pairs * n_pq
    dtype = positions.dtype
    device = positions.device

    feat2 = torch.zeros((n_atoms, n_feat2), dtype=dtype, device=device)
    feat3 = torch.zeros((n_atoms, n_feat3), dtype=dtype, device=device)

    if len(i_idx) == 0:
        return torch.cat([feat2, feat3], dim=-1), torch.empty(0, dtype=dtype, device=device)

    i_t = torch.as_tensor(i_idx, dtype=torch.long, device=device)
    j_t = torch.as_tensor(j_idx, dtype=torch.long, device=device)
    s_t = torch.as_tensor(shifts, dtype=dtype, device=device)

    vec = positions[j_t] - positions[i_t] + s_t @ cell
    dist = torch.linalg.norm(vec, dim=-1).clamp(min=1e-8)

    # Strictly bounded [0, 1] radial basis f(r) = max(0, 1 - r / r_c)
    f2 = torch.clamp(1.0 - dist / cfg.rcut2, min=0.0)
    sp_j = species_idx[j_t]
    p2_vals = torch.stack([f2.pow(p) for p in cfg.p2], dim=-1)
    for sj in range(n_sp):
        mask = sp_j == sj
        if mask.any():
            col0 = sj * n_p2
            feat2[:, col0 : col0 + n_p2] = feat2[:, col0 : col0 + n_p2].index_add(0, i_t[mask], p2_vals[mask])

    if triplets is None:
        triplets = _precompute_triplets(
            n_atoms, i_idx, j_idx, dist.detach().cpu().numpy(), species_idx.detach().cpu().numpy(), pair_to_idx, cfg.rcut3
        )
    tri_c, tri_ea, tri_eb, tri_ch = triplets
    if len(tri_ea) > 0:
        ea_t = torch.as_tensor(tri_ea, dtype=torch.long, device=device)
        eb_t = torch.as_tensor(tri_eb, dtype=torch.long, device=device)
        c_t = torch.as_tensor(tri_c, dtype=torch.long, device=device)
        ch_t = torch.as_tensor(tri_ch, dtype=torch.long, device=device)

        v_jk = vec[eb_t] - vec[ea_t]
        d_jk = torch.linalg.norm(v_jk, dim=-1).clamp(min=1e-8)
        f_jk = torch.clamp(1.0 - d_jk / cfg.rcut3, min=0.0)
        f_ij = torch.clamp(1.0 - dist[ea_t] / cfg.rcut3, min=0.0)
        f_ik = torch.clamp(1.0 - dist[eb_t] / cfg.rcut3, min=0.0)

        f_pair_base = f_ij * f_ik
        terms = []
        for p in cfg.p3:
            fp = f_pair_base.pow(p)
            for q in cfg.q3:
                terms.append(fp * f_jk.pow(q))
        tri_vals = torch.stack(terms, dim=-1)

        for ch_id in range(n_pairs):
            cmask = ch_t == ch_id
            if cmask.any():
                col0 = ch_id * n_pq
                feat3[:, col0 : col0 + n_pq] = feat3[:, col0 : col0 + n_pq].index_add(0, c_t[cmask], tri_vals[cmask])

    return torch.cat([feat2, feat3], dim=-1), dist


class _ResidualEDDPNet(nn.Module):
    """Per-species Residual Linear + 1-hidden-layer SiLU MLP with fast analytical input gradient."""

    def __init__(self, n_species: int, in_dim: int, hidden_dim: int):
        super().__init__()
        self.linears = nn.ModuleList([nn.Linear(in_dim, 1) for _ in range(n_species)])
        self.w1 = nn.ParameterList([nn.Parameter(torch.empty(hidden_dim, in_dim)) for _ in range(n_species)])
        self.b1 = nn.ParameterList([nn.Parameter(torch.zeros(hidden_dim)) for _ in range(n_species)])
        self.w2 = nn.ParameterList([nn.Parameter(torch.empty(1, hidden_dim)) for _ in range(n_species)])
        for s in range(n_species):
            nn.init.kaiming_uniform_(self.w1[s], a=np.sqrt(5))
            nn.init.normal_(self.w2[s], std=0.05)

    def forward_with_grad(self, feats: torch.Tensor, species_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (per_atom_energy [N], dE/dfeat [N, D]) in closed form — differentiable w.r.t. weights!"""
        n_atoms, in_dim = feats.shape
        out = torch.zeros(n_atoms, dtype=feats.dtype, device=feats.device)
        d_out = torch.zeros((n_atoms, in_dim), dtype=feats.dtype, device=feats.device)
        for s_idx in range(len(self.linears)):
            mask = species_idx == s_idx
            if mask.any():
                x = feats[mask]  # (Ns, D)
                lin_w = self.linears[s_idx].weight  # (1, D)
                lin_b = self.linears[s_idx].bias  # (1,)
                z = x @ self.w1[s_idx].T + self.b1[s_idx]  # (Ns, H)
                sig = torch.sigmoid(z)
                h = z * sig  # SiLU(z)
                # d(SiLU)/dz = sig * (1 + z * (1 - sig))
                dsilu = sig * (1.0 + z * (1.0 - sig))
                e_s = (x @ lin_w.T + lin_b + h @ self.w2[s_idx].T).squeeze(-1)
                # dE/dx = lin_w + (w2 * dsilu) @ w1
                de_dx = lin_w + (dsilu * self.w2[s_idx]) @ self.w1[s_idx]
                out[mask] = e_s
                d_out[mask] = de_dx
        return out, d_out

    def forward(self, feats: torch.Tensor, species_idx: torch.Tensor) -> torch.Tensor:
        e, _ = self.forward_with_grad(feats, species_idx)
        return e


class EDDPEnsemble:
    """Ephemeral Data-Derived Potential ensemble with precomputed-Jacobian Energy+Force training & NNLS."""

    def __init__(self, cfg: EDDPConfig):
        self.cfg = cfg
        self.sp_to_idx, self.pair_to_idx = _species_pair_index(cfg.species)
        self.models: list[_ResidualEDDPNet] = []
        self.nnls_weights: np.ndarray = np.array([])
        self.active_indices: list[int] = []
        self.feat_mean: torch.Tensor | None = None
        self.feat_std: torch.Tensor | None = None
        self.energy_shift: float = 0.0
        self.energy_scale: float = 1.0
        self.train_rmse: float = float("nan")
        self.val_rmse: float = float("nan")

    def _extract_graph(self, atoms: Atoms):
        i_idx, j_idx, shifts = primitive_neighbor_list(
            "ijS", pbc=atoms.pbc, cell=atoms.cell.array, positions=atoms.positions, cutoff=self.cfg.rcut2
        )
        sp_idx = np.array([self.sp_to_idx[s] for s in atoms.get_chemical_symbols()], dtype=np.int64)
        return i_idx, j_idx, shifts, sp_idx

    def _core_repulsion_energy(self, dist: torch.Tensor) -> torch.Tensor:
        if dist.numel() == 0:
            return torch.tensor(0.0, dtype=dist.dtype, device=dist.device)
        d = dist.clamp(min=0.25)
        rep = torch.clamp(self.cfg.r_rep - d, min=0.0).pow(4) * self.cfg.rep_strength
        return 0.5 * rep.sum()

    def _precompute_struct_cache(self, atoms: Atoms, need_jacobian: bool = True) -> dict:
        """Precompute features, core repulsion energy/forces, and dX/dR Jacobian once per structure."""
        i_idx, j_idx, shifts, sp_idx_np = self._extract_graph(atoms)
        pos = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=need_jacobian)
        cell = torch.tensor(atoms.cell.array, dtype=torch.float64)
        sp_idx = torch.tensor(sp_idx_np, dtype=torch.long)

        if not need_jacobian:
            with torch.no_grad():
                feats, dist = compute_eddp_features_torch(pos, cell, sp_idx, i_idx, j_idx, shifts, self.cfg)
                e_rep = float(self._core_repulsion_energy(dist).item())
            return {"feats": feats, "sp_idx": sp_idx, "e_rep": e_rep, "f_rep": None, "jac": None}

        feats, dist = compute_eddp_features_torch(pos, cell, sp_idx, i_idx, j_idx, shifts, self.cfg)
        e_rep_t = self._core_repulsion_energy(dist)
        if e_rep_t.requires_grad:
            f_rep = -torch.autograd.grad(e_rep_t, pos, retain_graph=True)[0].detach()
        else:
            f_rep = torch.zeros_like(pos)

        n_atoms, d_feat = feats.shape
        # Compute Jacobian d(feats_flat)/d(pos) via fast vector-Jacobian products over feature columns?
        # Even faster: loop over D columns (D ~ 24-30) with sum over atoms i -> wait, atoms interact!
        # Since N_atoms <= 16 and D <= 36, compute exact jac (N, D, N, 3) by looping over (N*3) or (N*D).
        # Wait: N*3 is ONLY 18 for Ti2O4 (vs N*D = 180)! Use forward-mode JVP or reverse over N*D?
        # PyTorch torch.func.jacfwd over pos (N*3 = 18 tangents) is 10x faster than jacrev over N*D!
        # Actually, compute via reverse over D columns? No: each atom i's feature depends on neighbors j.
        # Let's compute exact d(feats)/d(pos) via torch.autograd.functional.jacobian or loop over (n, c) using forward finite/JVP?
        # Wait: exact torch.autograd.grad over d in range(D) only gives sum_i dX_{i,d}/dR_j, NOT per-i!
        # Let's check: for each atom i (6-12 atoms) and feature d: N*D is 144-360 calls — let's use torch.func.jacfwd!
        triplets = _precompute_triplets(
            n_atoms, i_idx, j_idx, dist.detach().cpu().numpy(), sp_idx_np, self.pair_to_idx, self.cfg.rcut3
        )

        def _feat_fn(p: torch.Tensor) -> torch.Tensor:
            f_out, _ = compute_eddp_features_torch(p, cell, sp_idx, i_idx, j_idx, shifts, self.cfg, triplets=triplets)
            return f_out

        # Exact forward-mode Jacobian: only 3*N_atoms directional passes (18 passes for 6 atoms)!
        jac = torch.func.jacfwd(_feat_fn)(pos.detach()).detach()  # shape: (N, D, N, 3)
        return {
            "feats": feats.detach(),
            "sp_idx": sp_idx,
            "e_rep": float(e_rep_t.detach().item()),
            "f_rep": f_rep,
            "jac": jac,
        }

    def _atoms_to_features(self, atoms: Atoms, require_grad: bool = False):
        i_idx, j_idx, shifts, sp_idx_np = self._extract_graph(atoms)
        pos = torch.tensor(atoms.positions, dtype=torch.float64, requires_grad=require_grad)
        cell = torch.tensor(atoms.cell.array, dtype=torch.float64, requires_grad=require_grad)
        sp_idx = torch.tensor(sp_idx_np, dtype=torch.long)
        if require_grad:
            strain = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
            sym_strain = 0.5 * (strain + strain.T)
            deform = torch.eye(3, dtype=torch.float64) + sym_strain
            pos_def = pos @ deform
            cell_def = cell @ deform
            feats, dist = compute_eddp_features_torch(pos_def, cell_def, sp_idx, i_idx, j_idx, shifts, self.cfg)
            return feats, dist, sp_idx, pos, strain
        with torch.no_grad():
            feats, dist = compute_eddp_features_torch(pos, cell, sp_idx, i_idx, j_idx, shifts, self.cfg)
        return feats, dist, sp_idx

    def fit(
        self,
        structures: Sequence[Atoms],
        energies: Sequence[float],
        forces: Sequence[np.ndarray] | None = None,
        group_ids: Sequence[int] | None = None,
        fixed_val_groups: set[int] | None = None,
        val_fraction: float = 0.2,
        struct_caches: list[dict] | None = None,
    ) -> dict:
        """Train ensemble on Energy + Forces (when provided) with group-split early stopping & NNLS."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.cfg.seed)
        n_total = len(structures)
        use_forces = forces is not None and self.cfg.force_weight > 0.0

        if group_ids is not None:
            g_arr = np.asarray(group_ids, dtype=np.int64)
            if fixed_val_groups is not None:
                val_g_set = set(fixed_val_groups)
            else:
                uniq_g = np.unique(g_arr)
                perm_g = rng.permutation(uniq_g)
                n_val_g = max(3, int(round(len(uniq_g) * val_fraction)))
                val_g_set = set(perm_g[:n_val_g].tolist())
            val_ids = np.array([i for i, g in enumerate(g_arr) if g in val_g_set], dtype=np.int64)
            train_ids = np.array([i for i, g in enumerate(g_arr) if g not in val_g_set], dtype=np.int64)
        else:
            perm = rng.permutation(n_total)
            n_val = max(8, int(n_total * val_fraction))
            val_ids = np.sort(perm[:n_val])
            train_ids = np.sort(perm[n_val:])

        # Build or reuse precomputed feature + Jacobian caches
        caches = struct_caches if struct_caches is not None else [
            self._precompute_struct_cache(a, need_jacobian=use_forces) for a in structures
        ]

        all_feats = [c["feats"] for c in caches]
        all_sp = [c["sp_idx"] for c in caches]
        all_e_res_pa = [(e - c["e_rep"]) / len(a) for a, e, c in zip(structures, energies, caches)]
        all_e_raw_pa = [e / len(a) for a, e in zip(structures, energies)]

        if use_forces:
            all_f_res = [
                torch.tensor(f, dtype=torch.float64) - c["f_rep"] for f, c in zip(forces, caches)
            ]
        else:
            all_f_res = None

        # Standardize features on training split
        train_feat_cat = torch.cat([all_feats[i] for i in train_ids], dim=0)
        self.feat_mean = train_feat_cat.mean(dim=0)
        self.feat_std = train_feat_cat.std(dim=0).clamp(min=1e-4)
        in_dim = train_feat_cat.shape[1]

        train_e = np.array([all_e_res_pa[i] for i in train_ids], dtype=np.float64)
        self.energy_shift = float(train_e.mean())
        self.energy_scale = float(max(train_e.std(), 1e-3))

        raw_e_arr = np.array(all_e_raw_pa, dtype=np.float64)
        e_min_tr = float(raw_e_arr[train_ids].min())
        ew_scale = self.cfg.energy_weight_scale
        sample_weights = torch.tensor(
            1.0 / (1.0 + np.square(np.maximum(raw_e_arr - e_min_tr, 0.0) / ew_scale)),
            dtype=torch.float64,
        )

        norm_feats = [(f - self.feat_mean) / self.feat_std for f in all_feats]
        targets_e_norm = torch.tensor(
            [(e - self.energy_shift) / self.energy_scale for e in all_e_res_pa], dtype=torch.float64
        )

        # Pre-scale Jacobians by (energy_scale / feat_std) so F_pred = -einsum('id,idjc->jc', dE_norm/dX_norm, J_scaled)
        if use_forces:
            inv_std = (self.energy_scale / self.feat_std).view(1, -1, 1, 1)
            scaled_jacs = [c["jac"] * inv_std for c in caches]
        else:
            scaled_jacs = None

        def _pack_energy_batch(ids: np.ndarray):
            f_cat = torch.cat([norm_feats[i] for i in ids], dim=0)
            s_cat = torch.cat([all_sp[i] for i in ids], dim=0)
            counts = torch.tensor([len(all_sp[i]) for i in ids], dtype=torch.float64)
            mol_idx = torch.repeat_interleave(torch.arange(len(ids), dtype=torch.long), counts.long())
            y = targets_e_norm[ids]
            w = sample_weights[ids]
            return f_cat, s_cat, mol_idx, counts, y, w

        val_f, val_s, val_mol, val_cnt, val_y, val_w = _pack_energy_batch(val_ids)
        tr_f, tr_s, tr_mol, tr_cnt, _, _ = _pack_energy_batch(train_ids)

        # Group structures by atom count N for 10x faster batched einsum force calculation
        def _build_batched_force_groups(ids: np.ndarray):
            groups: dict[int, list[tuple[int, int, int]]] = {}
            offset = 0
            for idx in ids:
                n_a = len(all_sp[idx])
                groups.setdefault(n_a, []).append((int(idx), offset, offset + n_a))
                offset += n_a
            batched = []
            for n_a, items in groups.items():
                atom_indices = torch.tensor(
                    [k for _, a0, a1 in items for k in range(a0, a1)], dtype=torch.long
                )
                j_batch = torch.stack([scaled_jacs[idx] for idx, _, _ in items], dim=0)  # (B, N, D, N, 3)
                f_batch = torch.stack([all_f_res[idx] for idx, _, _ in items], dim=0)  # (B, N, 3)
                w_batch = torch.tensor([float(sample_weights[idx]) for idx, _, _ in items], dtype=torch.float64)
                batched.append((n_a, len(items), atom_indices, j_batch, f_batch, w_batch))
            return batched

        val_force_groups = _build_batched_force_groups(val_ids) if use_forces else None

        def _eval_energy_and_force_loss(
            net: _ResidualEDDPNet,
            f_cat: torch.Tensor,
            s_cat: torch.Tensor,
            mol_idx: torch.Tensor,
            counts: torch.Tensor,
            y_e: torch.Tensor,
            w_norm: torch.Tensor,
            force_groups,
        ):
            n_struct = len(counts)
            if force_groups is None:
                atom_e = net(f_cat, s_cat)
                sum_e = torch.zeros(n_struct, dtype=torch.float64)
                sum_e.index_add_(0, mol_idx, atom_e)
                e_pred = sum_e / counts
                return (w_norm * (e_pred - y_e).pow(2)).mean()

            atom_e, d_atom_e = net.forward_with_grad(f_cat, s_cat)
            sum_e = torch.zeros(n_struct, dtype=torch.float64)
            sum_e.index_add_(0, mol_idx, atom_e)
            e_pred = sum_e / counts
            loss_e = (w_norm * (e_pred - y_e).pow(2)).mean()

            f_loss_acc = torch.tensor(0.0, dtype=torch.float64)
            w_sum = 0.0
            for n_a, b_sz, a_idx, j_batch, f_batch, w_batch in force_groups:
                d_sub = d_atom_e[a_idx].view(b_sz, n_a, -1)  # (B, N, D)
                f_pred = -torch.einsum("bid,bidjc->bjc", d_sub, j_batch)  # (B, N, 3)
                mse_per_struct = (f_pred - f_batch).pow(2).mean(dim=(1, 2))  # (B,)
                f_loss_acc = f_loss_acc + (w_batch * mse_per_struct).sum()
                w_sum += float(w_batch.sum().item())
            loss_f = f_loss_acc / max(w_sum, 1e-6)
            return loss_e + (self.cfg.force_weight / (self.energy_scale**2)) * loss_f

        self.models = []
        val_preds = np.zeros((len(val_ids), self.cfg.n_ensemble), dtype=np.float64)
        train_preds = np.zeros((len(train_ids), self.cfg.n_ensemble), dtype=np.float64)
        vw_norm = val_w / val_w.mean().clamp(min=1e-6)

        for m in range(self.cfg.n_ensemble):
            torch.manual_seed(self.cfg.seed + 100 * m)
            net = _ResidualEDDPNet(len(self.cfg.species), in_dim, self.cfg.hidden_dim).double()
            sub_size = max(8, int(0.85 * len(train_ids)))
            sub_ids = rng.choice(train_ids, size=sub_size, replace=False)
            bf, bs, bmol, bcnt, by, bw = _pack_energy_batch(sub_ids)
            bw_norm = bw / bw.mean().clamp(min=1e-6)
            sub_force_groups = _build_batched_force_groups(sub_ids) if use_forces else None

            opt = torch.optim.AdamW(net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.cfg.adam_epochs, eta_min=2e-4)

            best_val_loss = float("inf")
            best_state = None
            for ep in range(self.cfg.adam_epochs):
                opt.zero_grad()
                loss = _eval_energy_and_force_loss(net, bf, bs, bmol, bcnt, by, bw_norm, sub_force_groups)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
                sched.step()

                if (ep + 1) % 30 == 0 or ep == self.cfg.adam_epochs - 1:
                    with torch.no_grad():
                        v_loss = float(
                            _eval_energy_and_force_loss(
                                net, val_f, val_s, val_mol, val_cnt, val_y, vw_norm, val_force_groups
                            ).item()
                        )
                        if v_loss < best_val_loss:
                            best_val_loss = v_loss
                            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

            if best_state is not None:
                net.load_state_dict(best_state)
            net.eval()
            self.models.append(net)
            with torch.no_grad():
                atom_vp = net(val_f, val_s)
                sum_vp = torch.zeros(len(val_ids), dtype=torch.float64)
                sum_vp.index_add_(0, val_mol, atom_vp)
                val_preds[:, m] = (sum_vp / val_cnt).numpy() * self.energy_scale + self.energy_shift

                atom_tp = net(tr_f, tr_s)
                sum_tp = torch.zeros(len(train_ids), dtype=torch.float64)
                sum_tp.index_add_(0, tr_mol, atom_tp)
                train_preds[:, m] = (sum_tp / tr_cnt).numpy() * self.energy_scale + self.energy_shift

        val_true = np.array([all_e_res_pa[i] for i in val_ids], dtype=np.float64)
        train_true = np.array([all_e_res_pa[i] for i in train_ids], dtype=np.float64)

        sqrt_vw = np.sqrt(val_w.numpy())
        reg_lam = 0.02 * float(np.sqrt(len(val_ids)))
        a_mat = np.vstack([val_preds * sqrt_vw[:, None], reg_lam * np.eye(self.cfg.n_ensemble)])
        b_vec = np.concatenate([val_true * sqrt_vw, np.zeros(self.cfg.n_ensemble)])
        weights, _ = nnls(a_mat, b_vec)
        if weights.sum() < 1e-8:
            weights = np.ones(self.cfg.n_ensemble) / self.cfg.n_ensemble
        else:
            weights = weights / weights.sum()

        self.nnls_weights = weights
        self.active_indices = [i for i, w in enumerate(weights) if w > 1e-4]

        val_ens = val_preds @ weights
        train_ens = train_preds @ weights
        val_raw_e = raw_e_arr[val_ids]
        low_mask = val_raw_e <= (float(val_raw_e.min()) + 0.5)
        self.val_rmse = float(np.sqrt(np.mean((val_ens - val_true) ** 2)))
        low_val_rmse = float(np.sqrt(np.mean((val_ens[low_mask] - val_true[low_mask]) ** 2))) if low_mask.any() else self.val_rmse
        self.train_rmse = float(np.sqrt(np.mean((train_ens - train_true) ** 2)))

        val_force_rmse = float("nan")
        if use_forces and val_force_groups:
            f_sq = []
            with torch.no_grad():
                d_ens = torch.zeros_like(val_f)
                for idx in self.active_indices:
                    _, d_m = self.models[idx].forward_with_grad(val_f, val_s)
                    d_ens = d_ens + float(self.nnls_weights[idx]) * d_m
                for n_a, b_sz, a_idx, j_batch, f_batch, _ in val_force_groups:
                    d_sub = d_ens[a_idx].view(b_sz, n_a, -1)
                    f_pred = -torch.einsum("bid,bidjc->bjc", d_sub, j_batch)
                    f_sq.append(((f_pred - f_batch) ** 2).numpy().ravel())
            if f_sq:
                val_force_rmse = float(np.sqrt(np.mean(np.concatenate(f_sq))))

        fit_dt = time.perf_counter() - t0
        return {
            "fit_time_s": fit_dt,
            "n_train": int(len(train_ids)),
            "n_val": int(len(val_ids)),
            "n_active_models": len(self.active_indices),
            "n_total_models": self.cfg.n_ensemble,
            "nnls_weights": [float(w) for w in weights],
            "train_rmse_mev": self.train_rmse * 1000.0,
            "val_rmse_mev": self.val_rmse * 1000.0,
            "low_e_val_rmse_mev": low_val_rmse * 1000.0,
            "val_force_rmse_eva": val_force_rmse,
        }

    def predict_energy_and_std(self, atoms: Atoms) -> tuple[float, float]:
        feats, dist, sp_idx = self._atoms_to_features(atoms, require_grad=False)
        norm_f = (feats - self.feat_mean) / self.feat_std
        e_rep = float(self._core_repulsion_energy(dist).item())

        all_member_e = []
        weighted_e = 0.0
        with torch.no_grad():
            for idx, net in enumerate(self.models):
                e_m = float((net(norm_f, sp_idx) * self.energy_scale + self.energy_shift).sum().item()) + e_rep
                all_member_e.append(e_m / len(atoms))
                if self.nnls_weights[idx] > 1e-4:
                    weighted_e += float(self.nnls_weights[idx]) * e_m
        return weighted_e, float(np.std(all_member_e))

    def predict_energy_forces_stress(self, atoms: Atoms):
        feats, dist, sp_idx, pos, strain = self._atoms_to_features(atoms, require_grad=True)
        norm_f = (feats - self.feat_mean) / self.feat_std

        total_energy = self._core_repulsion_energy(dist)
        for idx in self.active_indices:
            w = float(self.nnls_weights[idx])
            e_atom = self.models[idx](norm_f, sp_idx) * self.energy_scale + self.energy_shift
            total_energy = total_energy + w * e_atom.sum()

        grad_pos, grad_strain = torch.autograd.grad(total_energy, (pos, strain))
        forces = -grad_pos.detach().cpu().numpy()
        vol = abs(atoms.get_volume())
        stress_3x3 = grad_strain.detach().cpu().numpy() / max(vol, 1e-6)
        stress_voigt = np.array(
            [
                stress_3x3[0, 0],
                stress_3x3[1, 1],
                stress_3x3[2, 2],
                0.5 * (stress_3x3[1, 2] + stress_3x3[2, 1]),
                0.5 * (stress_3x3[0, 2] + stress_3x3[2, 0]),
                0.5 * (stress_3x3[0, 1] + stress_3x3[1, 0]),
            ],
            dtype=np.float64,
        )

        with torch.no_grad():
            norm_f_det = norm_f.detach()
            e_rep_val = float(self._core_repulsion_energy(dist.detach()).item())
            member_e = [
                (float((net(norm_f_det, sp_idx) * self.energy_scale + self.energy_shift).sum().item()) + e_rep_val)
                / len(atoms)
                for net in self.models
            ]
        return float(total_energy.detach().item()), forces, stress_voigt, float(np.std(member_e))


class EDDPCalculator(Calculator):
    implemented_properties = ["energy", "forces", "stress"]

    def __init__(self, ensemble: EDDPEnsemble, **kwargs):
        super().__init__(**kwargs)
        self.ensemble = ensemble

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        if set(properties) == {"energy"}:
            energy, e_std = self.ensemble.predict_energy_and_std(self.atoms)
            self.results["energy"] = energy
            self.results["energy_std_per_atom"] = e_std
        else:
            energy, forces, stress, e_std = self.ensemble.predict_energy_forces_stress(self.atoms)
            self.results["energy"] = energy
            self.results["forces"] = forces
            self.results["stress"] = stress
            self.results["energy_std_per_atom"] = e_std
