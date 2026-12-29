from __future__ import annotations

import argparse
import logging
import math
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Subset

from main_classification import CachedGraphDataset, collate_fn_dynamic_graph
from utils.graph_transformer_encoder import DynamicGraphTransformerEncoder
from utils.spe import BrainSPE

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    if z1.size(0) <= 1:
        return z1.new_zeros(())
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / max(temperature, 1e-6)
    labels = torch.arange(z1.size(0), device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def _drop_edges(edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor], drop_ratio: float):
    if drop_ratio <= 0 or edge_index.numel() == 0:
        return edge_index, edge_weight
    row, col = edge_index
    keep_self = row == col
    keep = torch.rand(edge_index.shape[1], device=edge_index.device) > drop_ratio
    keep = keep | keep_self
    if not keep.any():
        keep[torch.randint(0, keep.numel(), (1,), device=edge_index.device)] = True
    edge_index = edge_index[:, keep]
    if edge_weight is not None:
        edge_weight = edge_weight[keep]
    return edge_index, edge_weight


def _mask_node_features(x: torch.Tensor, mask_ratio: float) -> torch.Tensor:
    if mask_ratio <= 0:
        return x
    out = x.clone()
    n = out.shape[0]
    k = max(1, int(round(mask_ratio * n)))
    idx = torch.randperm(n, device=out.device)[:k]
    out[idx] = 0.0
    return out


def _temporal_crop(seq: torch.Tensor, min_ratio: float = 0.7) -> torch.Tensor:
    if seq.size(0) <= 1:
        return seq
    length = seq.size(0)
    min_len = max(1, int(math.ceil(length * min_ratio)))
    crop_len = int(torch.randint(min_len, length + 1, (1,), device=seq.device).item())
    if crop_len >= length:
        return seq
    start = int(torch.randint(0, length - crop_len + 1, (1,), device=seq.device).item())
    return seq[start:start + crop_len]


class GraphStateEncoder(nn.Module):
    """S3: SPE-enhanced graph Transformer and graph-level readout."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        spe_dim: int = 32,
        num_eig: int = 16,
        num_psi: int = 4,
        rho_hidden: int = 64,
        psi_hidden: int = 32,
        tfm_layers: int = 4,
        tfm_heads: int = 8,
        tfm_ffn_dim: Optional[int] = None,
        tfm_dropout: float = 0.1,
        spe_laplacian_self_loop: bool = False,
        spe_clip_pearson_negative: bool = True,
        spe_use_abs_weight: bool = False,
        spe_skip_first_eig: bool = True,
    ):
        super().__init__()
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.spe_dim = spe_dim
        self.brain_spe = BrainSPE(
            num_eig=num_eig,
            num_psi=num_psi,
            pe_dim=spe_dim,
            rho_hidden=rho_hidden,
            psi_hidden=psi_hidden,
            add_laplacian_self_loop=spe_laplacian_self_loop,
            clip_pearson_negative=spe_clip_pearson_negative,
            use_abs_weight=spe_use_abs_weight,
            skip_first_eig=spe_skip_first_eig,
        )
        self.encoder = DynamicGraphTransformerEncoder(
            in_dim=feat_dim + spe_dim,
            hidden_dim=hidden_dim,
            num_layers=tfm_layers,
            nhead=tfm_heads,
            dim_feedforward=tfm_ffn_dim,
            dropout=tfm_dropout,
            temporal_layers=0,
        )
        self.node_att = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        node_embeddings: list[torch.Tensor],
        adj_matrices: list,
        edge_weights: Optional[list],
        timestamp: int,
        feature_mask_ratio: float = 0.0,
        edge_drop_ratio: float = 0.0,
    ):
        device = next(self.parameters()).device
        ne_in = []
        am_in = []
        ts = max(1, int(timestamp))
        for t in range(ts):
            x = node_embeddings[t].to(device)
            edge_index = adj_matrices[t][0].to(device)
            edge_weight = None
            if edge_weights is not None:
                edge_weight = edge_weights[t][0].to(device)
            edge_index, edge_weight = _drop_edges(edge_index, edge_weight, edge_drop_ratio)
            x = _mask_node_features(x, feature_mask_ratio)
            spe = self.brain_spe(edge_index, x.shape[0], edge_weight=edge_weight)
            ne_in.append(torch.cat([x, spe], dim=-1))
            am_in.append([edge_index])

        node_hidden, _, _ = self.encoder(ne_in, am_in, ts)
        node_scores = torch.softmax(self.node_att(node_hidden).squeeze(-1), dim=1)
        graph_seq = (node_scores.unsqueeze(-1) * node_hidden).sum(dim=1)
        graph_global = graph_seq.mean(dim=0)
        return graph_seq, graph_global, node_hidden


class TimeAlignedExpander(nn.Module):
    """S4: expand each state embedding by duration and add learnable time embeddings."""

    def __init__(self, hidden_dim: int, max_time_steps: int = 512, time_unit: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_time_steps = max_time_steps
        self.time_unit = max(1, int(time_unit))
        self.time_embedding = nn.Embedding(max_time_steps, hidden_dim)

    def forward(self, graph_seq: torch.Tensor, durations: Optional[list[int]]) -> torch.Tensor:
        if graph_seq.size(0) == 0:
            raise ValueError("graph_seq must be non-empty")
        if durations is None:
            counts = [1 for _ in range(graph_seq.size(0))]
        else:
            counts = []
            for d in durations[:graph_seq.size(0)]:
                counts.append(max(1, int(math.ceil(float(d) / self.time_unit))))
            while len(counts) < graph_seq.size(0):
                counts.append(1)

        pieces = []
        for emb, count in zip(graph_seq, counts):
            pieces.append(emb.unsqueeze(0).expand(count, -1))
        expanded = torch.cat(pieces, dim=0)
        if expanded.size(0) > self.max_time_steps:
            idx = torch.linspace(
                0,
                expanded.size(0) - 1,
                steps=self.max_time_steps,
                device=expanded.device,
            ).long()
            expanded = expanded.index_select(0, idx)
        pos = torch.arange(expanded.size(0), device=expanded.device).clamp(max=self.max_time_steps - 1)
        return expanded + self.time_embedding(pos)


class BiMambaTemporalEncoder(nn.Module):
    """S5: bidirectional Mamba temporal encoder with gated fusion."""

    def __init__(self, hidden_dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 1, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.local_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=max(1, int(d_conv)),
            padding=max(1, int(d_conv)) - 1,
            groups=hidden_dim,
        )
        self.gate = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(hidden_dim)

        try:
            from selective_modeling.modules.graph_selective_modeling import Mamba

            self.forward_mamba = Mamba(
                d_model=hidden_dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                use_fast_path=False,
                device=None,
            )
            self.backward_mamba = Mamba(
                d_model=hidden_dim,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                use_fast_path=False,
                device=None,
            )
            self.use_mamba = True
            logger.info("[S5] Bidirectional Mamba loaded.")
        except Exception as e:
            self.use_mamba = False
            self.fallback_gru = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.fallback_proj = nn.Linear(2 * hidden_dim, hidden_dim)
            logger.warning(f"[S5] Mamba unavailable, using BiGRU fallback: {e}")

    def _local_temporal_features(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(seq)
        y = self.local_conv(x.t().unsqueeze(0))[..., :seq.size(0)]
        y = F.silu(y.squeeze(0).t())
        return y

    def forward(self, seq: torch.Tensor):
        if seq.dim() != 2:
            raise ValueError(f"seq must have shape (L, H), got {tuple(seq.shape)}")
        x = self._local_temporal_features(seq)
        if self.use_mamba:
            inp = x.unsqueeze(0)
            fwd = self.forward_mamba(inp, adjs=None).squeeze(0)
            bwd = self.backward_mamba(torch.flip(inp, dims=[1]), adjs=None)
            bwd = torch.flip(bwd, dims=[1]).squeeze(0)
            gate_f, gate_b = self.gate(seq).chunk(2, dim=-1)
            out = torch.sigmoid(gate_f) * fwd + torch.sigmoid(gate_b) * bwd
        else:
            out, _ = self.fallback_gru(x.unsqueeze(0))
            out = self.fallback_proj(out.squeeze(0))
        out = self.out_norm(self.dropout(out) + seq)
        pooled = out.mean(dim=0)
        return out, pooled


class DynamicBrainContrastiveClassifier(nn.Module):
    """S4-S6 classifier over cached state-level brain graphs."""

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int,
        num_classes: int,
        spe_dim: int = 32,
        num_eig: int = 16,
        num_psi: int = 4,
        rho_hidden: int = 64,
        psi_hidden: int = 32,
        tfm_layers: int = 4,
        tfm_heads: int = 8,
        tfm_ffn_dim: Optional[int] = None,
        tfm_dropout: float = 0.1,
        max_time_steps: int = 512,
        time_unit: int = 1,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 1,
        contrast_dim: int = 128,
        dropout: float = 0.3,
        spe_laplacian_self_loop: bool = False,
        spe_clip_pearson_negative: bool = True,
        spe_use_abs_weight: bool = False,
        spe_skip_first_eig: bool = True,
    ):
        super().__init__()
        self.graph_encoder = GraphStateEncoder(
            feat_dim=feat_dim,
            hidden_dim=hidden_dim,
            spe_dim=spe_dim,
            num_eig=num_eig,
            num_psi=num_psi,
            rho_hidden=rho_hidden,
            psi_hidden=psi_hidden,
            tfm_layers=tfm_layers,
            tfm_heads=tfm_heads,
            tfm_ffn_dim=tfm_ffn_dim,
            tfm_dropout=tfm_dropout,
            spe_laplacian_self_loop=spe_laplacian_self_loop,
            spe_clip_pearson_negative=spe_clip_pearson_negative,
            spe_use_abs_weight=spe_use_abs_weight,
            spe_skip_first_eig=spe_skip_first_eig,
        )
        self.time_expander = TimeAlignedExpander(hidden_dim, max_time_steps=max_time_steps, time_unit=time_unit)
        self.temporal_encoder = BiMambaTemporalEncoder(
            hidden_dim=hidden_dim,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
            dropout=dropout,
        )
        self.graph_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, contrast_dim),
        )
        self.time_projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, contrast_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def encode_one(
        self,
        node_embeddings,
        adj_matrices,
        edge_weights,
        timestamp: int,
        durations=None,
        feature_mask_ratio: float = 0.0,
        edge_drop_ratio: float = 0.0,
        temporal_crop_ratio: Optional[float] = None,
    ):
        graph_seq, graph_global, _ = self.graph_encoder(
            node_embeddings,
            adj_matrices,
            edge_weights,
            timestamp,
            feature_mask_ratio=feature_mask_ratio,
            edge_drop_ratio=edge_drop_ratio,
        )
        aligned = self.time_expander(graph_seq, durations)
        if temporal_crop_ratio is not None:
            aligned = _temporal_crop(aligned, min_ratio=temporal_crop_ratio)
        temporal_seq, dynamic_global = self.temporal_encoder(aligned)
        return {
            "graph_seq": graph_seq,
            "graph_global": graph_global,
            "aligned_seq": aligned,
            "temporal_seq": temporal_seq,
            "dynamic_global": dynamic_global,
        }

    def forward(
        self,
        node_embeddings,
        adj_matrices,
        edge_weights,
        timestamps,
        durations,
        make_views: bool = False,
        graph_feature_mask_ratio: float = 0.15,
        graph_edge_drop_ratio: float = 0.10,
        temporal_crop_ratio: float = 0.70,
    ):
        logits = []
        graph_repr = []
        time_repr = []
        graph_view1 = []
        graph_view2 = []
        time_view1 = []
        time_view2 = []

        for b in range(len(node_embeddings)):
            ts = int(timestamps[b].item()) if torch.is_tensor(timestamps[b]) else int(timestamps[b])
            dur = durations[b] if durations is not None else None
            enc = self.encode_one(node_embeddings[b], adj_matrices[b], edge_weights[b], ts, durations=dur)
            logits.append(self.classifier(enc["dynamic_global"]))
            graph_repr.append(self.graph_projector(enc["graph_global"]))
            time_repr.append(self.time_projector(enc["dynamic_global"]))

            if make_views:
                gv1 = self.encode_one(
                    node_embeddings[b],
                    adj_matrices[b],
                    edge_weights[b],
                    ts,
                    durations=dur,
                    feature_mask_ratio=graph_feature_mask_ratio,
                    edge_drop_ratio=graph_edge_drop_ratio,
                )
                gv2 = self.encode_one(
                    node_embeddings[b],
                    adj_matrices[b],
                    edge_weights[b],
                    ts,
                    durations=dur,
                    feature_mask_ratio=graph_feature_mask_ratio,
                    edge_drop_ratio=graph_edge_drop_ratio,
                )
                tv1 = self.encode_one(
                    node_embeddings[b],
                    adj_matrices[b],
                    edge_weights[b],
                    ts,
                    durations=dur,
                    temporal_crop_ratio=temporal_crop_ratio,
                )
                tv2 = self.encode_one(
                    node_embeddings[b],
                    adj_matrices[b],
                    edge_weights[b],
                    ts,
                    durations=dur,
                    temporal_crop_ratio=temporal_crop_ratio,
                )
                graph_view1.append(self.graph_projector(gv1["graph_global"]))
                graph_view2.append(self.graph_projector(gv2["graph_global"]))
                time_view1.append(self.time_projector(tv1["dynamic_global"]))
                time_view2.append(self.time_projector(tv2["dynamic_global"]))

        out = {
            "logits": torch.stack(logits, dim=0),
            "graph_repr": torch.stack(graph_repr, dim=0),
            "time_repr": torch.stack(time_repr, dim=0),
        }
        if make_views:
            out.update({
                "graph_view1": torch.stack(graph_view1, dim=0),
                "graph_view2": torch.stack(graph_view2, dim=0),
                "time_view1": torch.stack(time_view1, dim=0),
                "time_view2": torch.stack(time_view2, dim=0),
            })
        return out


def load_gmae_pretrained_graph_encoder(model: DynamicBrainContrastiveClassifier, ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt.get("model", ckpt)
    if not isinstance(sd, dict):
        logger.warning("[PRETRAIN] checkpoint has no state dict")
        return
    target = model.graph_encoder.state_dict()
    loadable = {}
    skipped = []
    for key, value in sd.items():
        if key.startswith("brain_spe."):
            new_key = key
        elif key.startswith("encoder."):
            new_key = key
        else:
            continue
        if new_key in target and target[new_key].shape == value.shape:
            loadable[new_key] = value
        else:
            skipped.append(key)
    missing, unexpected = model.graph_encoder.load_state_dict(loadable, strict=False)
    logger.info(
        f"[PRETRAIN] loaded {len(loadable)} graph encoder tensors from {ckpt_path}; "
        f"skipped={len(skipped)}, missing={len(missing)}, unexpected={len(unexpected)}"
    )


def evaluate(model, loader, device, criterion=None):
    model.eval()
    losses, labels_all, preds_all, probs_all = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            outputs = model(
                batch["node_embeddings"],
                batch["adj_matrices"],
                batch["edge_weights"],
                batch["timestamps"].to(device),
                batch.get("durations"),
                make_views=False,
            )
            labels = batch["label"].to(device)
            logits = outputs["logits"]
            if criterion is not None:
                losses.append(criterion(logits, labels).item())
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)
            labels_all.extend(labels.cpu().tolist())
            preds_all.extend(preds.cpu().tolist())
            if probs.shape[1] >= 2:
                probs_all.extend(probs[:, 1].detach().cpu().tolist())

    acc = float(np.mean(np.array(labels_all) == np.array(preds_all))) if labels_all else 0.0
    bal_acc = None
    auc = None
    if len(set(labels_all)) >= 2:
        bal_acc = balanced_accuracy_score(labels_all, preds_all)
        if len(probs_all) == len(labels_all):
            try:
                auc = roc_auc_score(labels_all, probs_all)
            except Exception:
                auc = None
    loss = float(np.mean(losses)) if losses else 0.0
    return {"loss": loss, "acc": acc, "bal_acc": bal_acc, "auc": auc}


def train_one_epoch(model, loader, optimizer, device, args, criterion):
    model.train()
    stats = {"loss": [], "ce": [], "graph": [], "time": [], "cross": []}
    correct, total = 0, 0
    for batch in loader:
        optimizer.zero_grad()
        labels = batch["label"].to(device)
        outputs = model(
            batch["node_embeddings"],
            batch["adj_matrices"],
            batch["edge_weights"],
            batch["timestamps"].to(device),
            batch.get("durations"),
            make_views=True,
            graph_feature_mask_ratio=args.graph_feature_mask_ratio,
            graph_edge_drop_ratio=args.graph_edge_drop_ratio,
            temporal_crop_ratio=args.temporal_crop_ratio,
        )
        logits = outputs["logits"]
        ce = criterion(logits, labels)
        graph_loss = info_nce_loss(outputs["graph_view1"], outputs["graph_view2"], args.temperature)
        time_loss = info_nce_loss(outputs["time_view1"], outputs["time_view2"], args.temperature)
        cross_loss = info_nce_loss(outputs["graph_repr"], outputs["time_repr"], args.temperature)
        loss = (
            args.lambda_cls * ce
            + args.lambda_graph * graph_loss
            + args.lambda_time * time_loss
            + args.lambda_cross * cross_loss
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
        stats["loss"].append(loss.item())
        stats["ce"].append(ce.item())
        stats["graph"].append(graph_loss.item())
        stats["time"].append(time_loss.item())
        stats["cross"].append(cross_loss.item())
    result = {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}
    result["acc"] = correct / max(1, total)
    return result


def parse_args():
    p = argparse.ArgumentParser(description="S4-S6 dynamic brain contrastive classifier")
    p.add_argument("--graph-cache-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="results/dynamic_contrastive_run")
    p.add_argument("--encoder-pretrain-path", type=str, default=None)
    p.add_argument("--freeze-graph-encoder", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-classes", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--cv-mode", type=str, default="single", choices=["single", "kfold"])
    p.add_argument("--num-folds", type=int, default=5)
    p.add_argument("--spe-dim", type=int, default=32)
    p.add_argument("--num-eig", type=int, default=16)
    p.add_argument("--num-psi", type=int, default=4)
    p.add_argument("--rho-hidden", type=int, default=64)
    p.add_argument("--psi-hidden", type=int, default=32)
    p.add_argument("--spe-laplacian-self-loop", action="store_true")
    p.add_argument("--spe-keep-negative-pearson", action="store_true")
    p.add_argument("--spe-abs-weight", action="store_true")
    p.add_argument("--spe-no-skip-first-eig", action="store_true")
    p.add_argument("--tfm-layers", type=int, default=4)
    p.add_argument("--tfm-heads", type=int, default=8)
    p.add_argument("--tfm-ffn-dim", type=int, default=None)
    p.add_argument("--tfm-dropout", type=float, default=0.1)
    p.add_argument("--max-time-steps", type=int, default=512)
    p.add_argument("--time-unit", type=int, default=1)
    p.add_argument("--mamba-d-state", type=int, default=16)
    p.add_argument("--mamba-d-conv", type=int, default=4)
    p.add_argument("--mamba-expand", type=int, default=1)
    p.add_argument("--contrast-dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--lambda-cls", type=float, default=1.0)
    p.add_argument("--lambda-graph", type=float, default=0.1)
    p.add_argument("--lambda-time", type=float, default=0.1)
    p.add_argument("--lambda-cross", type=float, default=0.1)
    p.add_argument("--graph-feature-mask-ratio", type=float, default=0.15)
    p.add_argument("--graph-edge-drop-ratio", type=float, default=0.10)
    p.add_argument("--temporal-crop-ratio", type=float, default=0.70)
    p.add_argument("--grad-clip", type=float, default=1.0)
    return p.parse_args()


def build_model(args, dataset, num_classes, device):
    model = DynamicBrainContrastiveClassifier(
        feat_dim=dataset.feat_dim,
        hidden_dim=args.hidden_dim,
        num_classes=num_classes,
        spe_dim=args.spe_dim,
        num_eig=args.num_eig,
        num_psi=args.num_psi,
        rho_hidden=args.rho_hidden,
        psi_hidden=args.psi_hidden,
        tfm_layers=args.tfm_layers,
        tfm_heads=args.tfm_heads,
        tfm_ffn_dim=args.tfm_ffn_dim,
        tfm_dropout=args.tfm_dropout,
        max_time_steps=args.max_time_steps,
        time_unit=args.time_unit,
        mamba_d_state=args.mamba_d_state,
        mamba_d_conv=args.mamba_d_conv,
        mamba_expand=args.mamba_expand,
        contrast_dim=args.contrast_dim,
        dropout=args.dropout,
        spe_laplacian_self_loop=args.spe_laplacian_self_loop,
        spe_clip_pearson_negative=not args.spe_keep_negative_pearson,
        spe_use_abs_weight=args.spe_abs_weight,
        spe_skip_first_eig=not args.spe_no_skip_first_eig,
    ).to(device)
    if args.encoder_pretrain_path:
        load_gmae_pretrained_graph_encoder(model, args.encoder_pretrain_path, device)
    if args.freeze_graph_encoder:
        for p in model.graph_encoder.parameters():
            p.requires_grad = False
        logger.info("[PRETRAIN] graph encoder frozen.")
    return model


def run_single(args, dataset, labels_all, num_classes, device):
    splitter_outer = StratifiedShuffleSplit(n_splits=1, train_size=0.6, test_size=0.4, random_state=42)
    train_idx, temp_idx = next(splitter_outer.split(range(len(dataset)), labels_all))
    temp_labels = [labels_all[i] for i in temp_idx]
    splitter_inner = StratifiedShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
    val_rel, test_rel = next(splitter_inner.split(range(len(temp_idx)), temp_labels))
    val_idx = [temp_idx[i] for i in val_rel]
    test_idx = [temp_idx[i] for i in test_rel]
    train_idx = list(train_idx)

    return train_eval_split(args, dataset, train_idx, val_idx, test_idx, num_classes, device, fold_name="single")


def train_eval_split(args, dataset, train_idx, val_idx, test_idx, num_classes, device, fold_name: str):
    train_labels = [dataset[i]["label"].item() for i in train_idx]
    logger.info(f"[{fold_name}] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    logger.info(f"[{fold_name}] train label dist = {Counter(train_labels)}")

    model = build_model(args, dataset, num_classes, device)
    counts = Counter(train_labels)
    class_weights = []
    for c in range(num_classes):
        count = counts.get(c, 0)
        class_weights.append(len(train_labels) / (num_classes * count) if count > 0 else 0.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_dynamic_graph)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_dynamic_graph)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_dynamic_graph)

    out_dir = Path(args.output_dir) / fold_name
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pth"
    best_val = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(args.num_epochs):
        train_stats = train_one_epoch(model, train_loader, optimizer, device, args, criterion)
        val_stats = evaluate(model, val_loader, device, criterion)
        scheduler.step(val_stats["loss"])
        row = {"epoch": epoch + 1, "train": train_stats, "val": val_stats}
        history.append(row)
        logger.info(
            f"[{fold_name}] Epoch {epoch+1}/{args.num_epochs} "
            f"loss={train_stats['loss']:.4f} ce={train_stats['ce']:.4f} "
            f"g={train_stats['graph']:.4f} t={train_stats['time']:.4f} x={train_stats['cross']:.4f} "
            f"val_loss={val_stats['loss']:.4f} val_acc={val_stats['acc']:.2%}"
        )
        if val_stats["loss"] < best_val:
            best_val = val_stats["loss"]
            best_epoch = epoch + 1
            torch.save({"model": model.state_dict(), "args": vars(args), "cache_meta": dataset.meta}, best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    test_stats = evaluate(model, test_loader, device, criterion)
    logger.info(f"[{fold_name}] best_epoch={best_epoch} test={test_stats}")
    result = {
        "fold": fold_name,
        "best_epoch": best_epoch,
        "history": history,
        "test": test_stats,
        "indices": {"train": train_idx, "val": val_idx, "test": test_idx},
    }
    torch.save(result, out_dir / "results.pth")
    return result


def main():
    args = parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    dataset = CachedGraphDataset(args.graph_cache_dir)
    labels_all = [dataset[i]["label"].item() for i in range(len(dataset))]
    unique_labels = sorted(set(labels_all))
    if len(unique_labels) < 2:
        raise RuntimeError("S4-S6 classification needs at least two classes in graph cache labels.")
    num_classes = args.num_classes if args.num_classes is not None else len(unique_labels)

    if args.cv_mode == "single":
        result = run_single(args, dataset, labels_all, num_classes, device)
        torch.save({"config": vars(args), "result": result, "cache_meta": dataset.meta}, Path(args.output_dir) / "results_single.pth")
    else:
        fold_results = []
        splitter = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=42)
        for fold, (train_val_idx, test_idx) in enumerate(splitter.split(range(len(dataset)), labels_all), start=1):
            train_val_idx = list(train_val_idx)
            test_idx = list(test_idx)
            train_val_labels = [labels_all[i] for i in train_val_idx]
            inner = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=fold)
            train_rel, val_rel = next(inner.split(range(len(train_val_idx)), train_val_labels))
            train_idx = [train_val_idx[i] for i in train_rel]
            val_idx = [train_val_idx[i] for i in val_rel]
            fold_results.append(
                train_eval_split(args, dataset, train_idx, val_idx, test_idx, num_classes, device, fold_name=f"fold_{fold}")
            )
        test_accs = [r["test"]["acc"] for r in fold_results]
        logger.info(f"KFold mean test acc = {np.mean(test_accs):.4f}")
        torch.save(
            {
                "config": vars(args),
                "fold_results": fold_results,
                "mean_test_acc": float(np.mean(test_accs)),
                "cache_meta": dataset.meta,
            },
            Path(args.output_dir) / "results_kfold.pth",
        )


if __name__ == "__main__":
    main()
