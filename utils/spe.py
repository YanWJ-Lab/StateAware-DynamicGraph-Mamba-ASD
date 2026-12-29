"""
Stable Expressive Positional Encodings (SPE), Huang et al., ICLR 2024.
Reference: https://github.com/Graph-COM/SPE

Lightweight single-graph implementation for brain FC graphs (moderate N):
  SPE(V, λ) ≈ ρ( [ V diag(ψ_ℓ(λ)) Vᵀ ]_{ℓ=1}^m )
with permutation-equivariant ψ_ℓ on eigenvalues; ρ uses per-node diag / row mean /
row std of each M_ℓ (equivariant under node relabeling).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


def edge_index_to_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    dtype: torch.dtype,
    device: torch.device,
    edge_weight: Optional[torch.Tensor] = None,
    clip_pearson_negative: bool = True,
    use_abs_weight: bool = False,
) -> torch.Tensor:
    """
    Undirected weighted adjacency (dense), **without double-counting** (i,j) and (j,i).

    Self-loop edges (i == j) are **dropped**. Directed edges are merged to canonical
    pairs (min(i,j), max(i,j)); duplicate weights are averaged.

    If ``clip_pearson_negative`` is True, edge weights are clamped to ≥ 0 before merge
    (common preprocessing for Pearson FC graphs).
    """
    adj = torch.zeros(num_nodes, num_nodes, dtype=dtype, device=device)
    if edge_index.numel() == 0:
        return adj
    row = edge_index[0].long()
    col = edge_index[1].long()
    if edge_weight is None:
        w = torch.ones(row.size(0), dtype=dtype, device=device)
    else:
        w = edge_weight.to(dtype=dtype, device=device)
    if use_abs_weight:
        w = w.abs()
    if clip_pearson_negative:
        w = w.clamp(min=0.0)
    sl = row != col
    if not sl.any():
        return adj
    row, col, w = row[sl], col[sl], w[sl]
    r = torch.minimum(row, col)
    c = torch.maximum(row, col)
    lin = (r * num_nodes + c).long()
    nlin = num_nodes * num_nodes
    sum_w = torch.zeros(nlin, dtype=dtype, device=device)
    cnt = torch.zeros(nlin, dtype=dtype, device=device)
    sum_w.index_add_(0, lin, w)
    cnt.index_add_(0, lin, torch.ones_like(w))
    mean_w = sum_w / cnt.clamp(min=1.0)
    nz = cnt > 0
    idx = torch.arange(nlin, device=device, dtype=torch.long)[nz]
    r_ = idx // num_nodes
    c_ = idx % num_nodes
    mw = mean_w[nz]
    adj[r_, c_] = mw
    adj[c_, r_] = mw
    return adj


def normalized_laplacian_dense(adj: torch.Tensor, add_self_loop: bool = False) -> torch.Tensor:
    """Symmetric normalized L = I - D^{-1/2} A D^{-1/2}. Self-loop on A is **off** by default."""
    a = adj.clone()
    if add_self_loop:
        a = a + torch.eye(a.size(0), dtype=a.dtype, device=a.device)
    deg = a.sum(dim=-1).clamp(min=1e-6)
    inv_sqrt = torch.pow(deg, -0.5)
    d_inv = torch.diag(inv_sqrt)
    l = torch.eye(a.size(0), dtype=a.dtype, device=a.device) - d_inv @ a @ d_inv
    return l


def smallest_eigenpairs(
    l: torch.Tensor, k: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return k smallest eigenpairs (λ ascending, columns of V are eigenvectors)."""
    n = l.size(0)
    k_eff = max(1, min(k, n))
    w, v = torch.linalg.eigh(l.double())
    w = w[:k_eff].to(dtype=l.dtype)
    v = v[:, :k_eff].to(dtype=l.dtype)
    return w, v


def _per_node_m_stats(m: torch.Tensor) -> torch.Tensor:
    """Per-node (diag, row_mean, row_std) for symmetric m, shape (N, 3)."""
    diag = torch.diagonal(m)
    row_mean = m.mean(dim=-1)
    row_std = m.std(dim=-1, unbiased=False)
    return torch.stack([diag, row_mean, row_std], dim=-1)


class PermEquivPsi(nn.Module):
    """ψ: ℝ^d → ℝ^d with ψ(Pλ) = P ψ(λ) via per-eigenvalue MLP + shared global context."""

    def __init__(self, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, lam: torch.Tensor) -> torch.Tensor:
        mean = lam.mean().expand_as(lam).unsqueeze(-1)
        std = lam.std(unbiased=False, dim=-1).clamp(min=1e-6).expand_as(lam).unsqueeze(-1)
        x = torch.cat([lam.unsqueeze(-1), mean, std], dim=-1)
        return self.net(x).squeeze(-1)


class BrainSPE(nn.Module):
    """
    Computes node-wise SPE of shape (N, pe_dim) from edge_index and optional edge_weight.
    """

    def __init__(
        self,
        num_eig: int = 16,
        num_psi: int = 4,
        pe_dim: int = 32,
        rho_hidden: int = 64,
        psi_hidden: int = 32,
        add_laplacian_self_loop: bool = False,
        clip_pearson_negative: bool = True,
        use_abs_weight: bool = False,
        skip_first_eig: bool = True,
    ):
        super().__init__()
        self.num_eig = num_eig
        self.num_psi = num_psi
        self.pe_dim = pe_dim
        self.psi_hidden = psi_hidden
        self.add_laplacian_self_loop = add_laplacian_self_loop
        self.clip_pearson_negative = clip_pearson_negative
        self.use_abs_weight = use_abs_weight
        self.skip_first_eig = skip_first_eig
        self.psi_nets = nn.ModuleList(PermEquivPsi(psi_hidden) for _ in range(num_psi))
        rho_in = num_psi * 3
        self.rho = nn.Sequential(
            nn.Linear(rho_in, rho_hidden),
            nn.ReLU(),
            nn.Linear(rho_hidden, pe_dim),
        )

    def forward(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
        edge_weight: Optional[torch.Tensor] = None,
        clip_pearson_negative: Optional[bool] = None,
    ) -> torch.Tensor:
        device, dtype = edge_index.device, torch.float32
        if num_nodes <= 0:
            raise ValueError("num_nodes must be positive")
        clip = self.clip_pearson_negative if clip_pearson_negative is None else clip_pearson_negative
        adj = edge_index_to_adjacency(
            edge_index,
            num_nodes,
            dtype,
            device,
            edge_weight=edge_weight,
            clip_pearson_negative=clip,
            use_abs_weight=self.use_abs_weight,
        )
        if adj.abs().sum() < 1e-8:
            return torch.zeros(num_nodes, self.pe_dim, device=device, dtype=dtype)

        l = normalized_laplacian_dense(adj, add_self_loop=self.add_laplacian_self_loop)
        n = l.size(0)
        k_req = min(n, self.num_eig + 1 if self.skip_first_eig else self.num_eig)
        lam, v = smallest_eigenpairs(l, k_req)
        if self.skip_first_eig and v.shape[1] > 1:
            lam, v = lam[1:], v[:, 1:]
        n_use = min(self.num_eig, lam.numel())
        lam, v = lam[:n_use], v[:, :n_use]

        row_feats = []
        for psi in self.psi_nets:
            c = psi(lam)
            m = (v * c.unsqueeze(0)) @ v.t()
            row_feats.append(_per_node_m_stats(m))
        h = torch.cat(row_feats, dim=-1)
        return self.rho(h)
