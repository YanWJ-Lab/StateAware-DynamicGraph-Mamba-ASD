import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data import Subset
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, GroupKFold, GroupShuffleSplit
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve, auc

from early_stopping import early_stopping
from collections import Counter
from utils.spe import BrainSPE
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# =========================================================
# CachedGraphDataset: only read .pt cache
# =========================================================
class CachedGraphDataset(Dataset):
    """
    Each pt file is one subject sample.
    Required keys in pt:
      - node_embeddings: List[Tensor] each (N, feat_dim)
      - adj_matrices: List[List[edge_index]]
      - timestamp: int
      - label: int
    """

    def __init__(self, cache_dir: str):
        self.cache_dir = Path(cache_dir)
        if not self.cache_dir.exists():
            raise FileNotFoundError(f"cache_dir not found: {self.cache_dir}")

        self.pt_files = sorted(list(self.cache_dir.glob("*.pt")))
        if len(self.pt_files) == 0:
            raise RuntimeError(f"No .pt files found in {self.cache_dir}")

        first = torch.load(self.pt_files[0], map_location="cpu")
        self.num_nodes = first["node_embeddings"][0].shape[0]
        self.feat_dim = first["node_embeddings"][0].shape[1]

        self.meta = {
            "feat_dim": int(first.get("feat_dim", self.feat_dim)),
            "feat_mode": first.get("feat_mode", None),
            "topk": first.get("topk", None),
            "n_states": first.get("n_states", None),
            "min_gap": first.get("min_gap", None),
            "max_segments": first.get("max_segments", None),
            "segmentation_mode": first.get("segmentation_mode", None),
            "site_present": "site_index" in first,
            "edge_weight_present": "edge_weights" in first,
            "event_labels_present": "event_labels" in first,
        }

        self.sites = None
        self.subject_ids = []
        sites_tmp = [] if "site_index" in first else None
        for pt in self.pt_files:
            d = torch.load(pt, map_location="cpu")
            sid = d.get("subject_id", Path(pt).stem)
            self.subject_ids.append(str(sid))
            if sites_tmp is not None:
                sites_tmp.append(int(d.get("site_index", -1)))
        if sites_tmp is not None:
            self.sites = sites_tmp

        logger.info(f"[CACHE] Loaded {len(self.pt_files)} pt files from: {self.cache_dir}")
        logger.info(f"[CACHE] num_nodes={self.num_nodes}, feat_dim={self.feat_dim}, meta={self.meta}")

    def __len__(self):
        return len(self.pt_files)

    def __getitem__(self, idx):
        data = torch.load(self.pt_files[idx], map_location="cpu")
        label = data["label"]
        if torch.is_tensor(label):
            label = int(label.item())
        site_index = data.get("site_index", None)
        sample = {
            "node_embeddings": data["node_embeddings"],
            "adj_matrices": data["adj_matrices"],
            "edge_weights": data.get("edge_weights", self._unit_edge_weights(data["adj_matrices"])),
            "events": data.get("events", None),
            "durations": data.get("durations", self._durations_from_events(data.get("events", None), int(data["timestamp"]))),
            "timestamp": int(data["timestamp"]),
            "label": torch.tensor(label, dtype=torch.long),
        }
        if site_index is not None:
            sample["site_index"] = torch.tensor(int(site_index), dtype=torch.long)
        return sample

    @staticmethod
    def _unit_edge_weights(adj_matrices):
        weights = []
        for edge_group in adj_matrices:
            weights.append([
                torch.ones(edge_index.shape[1], dtype=torch.float32)
                for edge_index in edge_group
            ])
        return weights

    @staticmethod
    def _durations_from_events(events, timestamp):
        if events is None:
            return [1 for _ in range(timestamp)]
        durations = []
        for s, e in events[:timestamp]:
            durations.append(max(1, int(e) - int(s) + 1))
        while len(durations) < timestamp:
            durations.append(1)
        return durations


def collate_fn_dynamic_graph(batch):
    node_embeddings_batch, adj_matrices_batch, edge_weights_batch, durations_batch, events_batch, timestamps, labels = [], [], [], [], [], [], []
    site_indices = []
    for sample in batch:
        node_embeddings_batch.append(sample["node_embeddings"])
        adj_matrices_batch.append(sample["adj_matrices"])
        edge_weights_batch.append(sample["edge_weights"])
        durations_batch.append(sample["durations"])
        events_batch.append(sample["events"])
        timestamps.append(sample["timestamp"])
        labels.append(sample["label"])
        if "site_index" in sample:
            site_indices.append(sample["site_index"])

    result = {
        "node_embeddings": node_embeddings_batch,
        "adj_matrices": adj_matrices_batch,
        "edge_weights": edge_weights_batch,
        "durations": durations_batch,
        "events": events_batch,
        "timestamps": torch.tensor(timestamps, dtype=torch.long),
        "label": torch.stack(labels)
    }
    if site_indices:
        result["site_index"] = torch.stack(site_indices)
    return result


def load_gmae_pretrained(model: nn.Module, ckpt_path: str, device: torch.device, spe_only: bool = False) -> None:
    """
    Load weights from ``pretrain_gmae.py`` checkpoint into ``model``.

    - ``brain_spe.*``: loaded when the model has ``brain_spe`` (``--use-spe`` on REDGSL / Mamba).
    - ``encoder.*``: loaded only when compatible: pretrain used REDGSL **and** this model's
      ``encoder`` is a :class:`REDGSL.REDGSL` instance. Transformer GMAE checkpoints skip
      encoder transfer (use Mamba / REDGSL as a fresh encoder; SPE still transfers).
    """
    from graph_encoder import REDGSL as REDGSLModule

    ckpt = torch.load(ckpt_path, map_location=device)
    sd = ckpt.get("model", ckpt)
    if not isinstance(sd, dict):
        logger.warning("GMAE pretrain: checkpoint has no state dict")
        return
    cfg = ckpt.get("config") or {}
    enc_type = cfg.get("encoder_type", "redgsl")

    spe = {k[len("brain_spe.") :]: v for k, v in sd.items() if k.startswith("brain_spe.")}
    if spe and getattr(model, "brain_spe", None) is not None:
        model.brain_spe.load_state_dict(spe, strict=False)
        logger.info(f"[PRETRAIN] Loaded brain_spe ({len(spe)} tensors) from {ckpt_path}")
    elif spe:
        logger.warning(
            f"[PRETRAIN] Checkpoint contains brain_spe but model has no brain_spe module "
            f"(enable --use-spe for classification)."
        )

    skip_encoder = spe_only or (enc_type == "transformer")
    if skip_encoder:
        if enc_type == "transformer":
            logger.info(
                "[PRETRAIN] encoder_type=transformer in ckpt: skipping encoder weights "
                "(downstream Mamba/REDGSL encoder is trained from scratch; SPE loaded if applicable)."
            )
        return

    enc = {k[len("encoder.") :]: v for k, v in sd.items() if k.startswith("encoder.")}
    if not enc or not hasattr(model, "encoder"):
        return
    if not isinstance(model.encoder, REDGSLModule):
        logger.info(
            f"[PRETRAIN] Model encoder is {type(model.encoder).__name__}, not REDGSL; "
            f"skipping encoder weight load from GMAE ckpt."
        )
        return
    info = model.encoder.load_state_dict(enc, strict=False)
    logger.info(
        f"[PRETRAIN] Loaded {len(enc)} REDGSL encoder keys from {ckpt_path} "
        f"(missing={len(info.missing_keys)}, unexpected={len(info.unexpected_keys)})"
    )


def load_redgsl_pretrained_encoder(model: nn.Module, ckpt_path: str, device: torch.device) -> None:
    """Backward-compatible alias for :func:`load_gmae_pretrained` (``spe_only=False``)."""
    load_gmae_pretrained(model, ckpt_path, device, spe_only=False)


class HCPTaskDataset(Dataset):
    def __init__(self, timeseries, task_design, window_size=50, stride=10):
        self.timeseries = timeseries
        self.task_design = task_design
        self.window_size = window_size
        self.stride = stride

        self.window_indices = []
        max_valid_start = len(self.timeseries) - self.window_size
        max_valid_mid = len(self.task_design) - 1
        for start_idx in range(0, max_valid_start + 1, self.stride):
            mid_idx = start_idx + self.window_size // 2
            if mid_idx <= max_valid_mid:
                self.window_indices.append(start_idx)

    def __len__(self):
        return len(self.window_indices)

    def __getitem__(self, idx):
        start_idx = self.window_indices[idx]
        end_idx = start_idx + self.window_size
        window_data = self.timeseries[start_idx:end_idx]

        mid_idx = start_idx + self.window_size // 2
        mid_idx = min(mid_idx, len(self.task_design) - 1)
        task_labels = self.task_design.iloc[mid_idx].values
        if task_labels[0] == 1:
            label = 0
        else:
            label = 1

        corr_matrix = torch.corrcoef(window_data.T)
        corr_matrix = torch.nan_to_num(corr_matrix, nan=0.0)
        adj_matrix = corr_matrix + torch.eye(corr_matrix.shape[0])

        return {
            "node_features": window_data.T,
            "adjacency": adj_matrix,
            "label": torch.tensor(label, dtype=torch.long),
        }


class REDGSL_Classifier(nn.Module):
    def __init__(
        self,
        num_nodes,
        feat_dim,
        hidden_dim,
        num_classes,
        use_spe: bool = False,
        spe_dim: int = 32,
        num_eig: int = 16,
        num_psi: int = 4,
        rho_hidden: int = 64,
        psi_hidden: int = 32,
        spe_add_laplacian_self_loop: bool = False,
        spe_clip_pearson_negative: bool = True,
        spe_use_abs_weight: bool = False,
        spe_skip_first_eig: bool = True,
        **redgsl_kwargs,
    ):
        super().__init__()
        from graph_encoder import REDGSL

        self.use_spe = use_spe
        self.spe_dim = spe_dim if use_spe else 0
        in_feats = feat_dim + spe_dim if use_spe else feat_dim
        if use_spe:
            self.brain_spe = BrainSPE(
                num_eig=num_eig,
                num_psi=num_psi,
                pe_dim=spe_dim,
                rho_hidden=rho_hidden,
                psi_hidden=psi_hidden,
                add_laplacian_self_loop=spe_add_laplacian_self_loop,
                clip_pearson_negative=spe_clip_pearson_negative,
                use_abs_weight=spe_use_abs_weight,
                skip_first_eig=spe_skip_first_eig,
            )
        else:
            self.brain_spe = None

        self.encoder = REDGSL(
            n_feats=in_feats,
            hidden_channels=hidden_dim,
            node_channels=hidden_dim,
            mamba_features=num_nodes,
            beta2=0.1,
            lamda_1=0.5,
            **redgsl_kwargs
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 4, num_classes)
        )

        self.node_att = nn.Linear(hidden_dim, 1)
        self.time_att = nn.Linear(hidden_dim, 1)

        logger.info(
            f"[MODEL] init: num_nodes={num_nodes}, feat_dim={feat_dim}, hidden_dim={hidden_dim}, "
            f"use_spe={use_spe}, in_feats={in_feats}"
        )

    def forward(self, node_embeddings, adj_matrices, timestamps, edge_weights=None):
        device = next(self.parameters()).device
        B = len(node_embeddings)

        outputs = []
        edge_losses_all = []
        inter_losses = []
        ts_list = [int(x.item()) for x in timestamps]

        for b in range(B):
            ts = ts_list[b]
            ne_b = [x.to(device) for x in node_embeddings[b][:ts]]
            am_b = [[edges[0].to(device)] for edges in adj_matrices[b][:ts]]
            ew_b = None
            if edge_weights is not None:
                ew_b = [[weights[0].to(device)] for weights in edge_weights[b][:ts]]

            if self.use_spe:
                ne_in = []
                for t in range(ts):
                    edge_weight = ew_b[t][0] if ew_b is not None else None
                    spe = self.brain_spe(am_b[t][0], ne_b[t].shape[0], edge_weight=edge_weight)
                    ne_in.append(torch.cat([ne_b[t], spe], dim=-1))
            else:
                ne_in = ne_b

            embs, edge_losses, inter_loss = self.encoder(ne_in, am_b, ts)
            node_scores = torch.softmax(self.node_att(embs).squeeze(-1), dim=1)
            weighted_nodes = (node_scores.unsqueeze(-1) * embs).sum(dim=1)
            time_scores = torch.softmax(self.time_att(weighted_nodes).squeeze(-1), dim=0)
            pooled = (time_scores.unsqueeze(-1) * weighted_nodes).sum(dim=0)
            out = self.classifier(pooled)

            outputs.append(out)
            edge_losses_all.append(edge_losses)
            inter_losses.append(inter_loss.mean())

        outputs = torch.stack(outputs, dim=0)
        inter_loss = torch.mean(torch.stack(inter_losses))
        return outputs, edge_losses_all, inter_loss


class BaselineClassifier(nn.Module):
    def __init__(self, feat_dim, hidden_dim, num_classes):
        super().__init__()
        self.mlp = nn.Linear(feat_dim, num_classes)

    def forward(self, node_embeddings, adj_matrices, timestamps, edge_weights=None):
        _ = edge_weights
        device = next(self.parameters()).device
        B = len(node_embeddings)
        ts_list = [int(x.item()) for x in timestamps]
        feats = []
        for b in range(B):
            ts = ts_list[b]
            ne_b = [x.to(device) for x in node_embeddings[b][:ts]]
            all_feats = torch.cat([x.reshape(-1, x.shape[-1]) for x in ne_b], dim=0)
            subj_feat = all_feats.mean(dim=0)
            feats.append(subj_feat)
        feats = torch.stack(feats, dim=0)
        outputs = self.mlp(feats)
        edge_losses_all = []
        inter_loss = torch.tensor(0.0, device=device)
        return outputs, edge_losses_all, inter_loss


class DG_Mamba_Classifier(nn.Module):
    def __init__(self, num_nodes, feature_dim, hidden_dim, num_classes):
        super().__init__()
        self.num_nodes = num_nodes
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        try:
            from selective_modeling.modules.graph_selective_modeling import Mamba

            self.encoder = Mamba(
                d_model=feature_dim,
                d_state=16,
                d_conv=4,
                expand=2,
                device=None,
            )
            self.dgmamba_available = True
            logger.info("DG-Mamba encoder loaded for HCP classifier")
        except ImportError as e:
            logger.warning(f"DG-Mamba import failed: {e}, using fallback MLP encoder")
            self.dgmamba_available = False
            self.encoder = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.BatchNorm1d(num_nodes),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.BatchNorm1d(num_nodes),
                nn.GELU(),
            )

        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Dropout(0.3),
            nn.GELU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

        self.apply(init_weights)
        logger.info(
            f"DG_Mamba_Classifier initialized with {sum(p.numel() for p in self.parameters()):,} parameters"
        )

    def forward(self, node_features, adjacency):
        if self.dgmamba_available:
            batch_size = node_features.shape[0]
            adjs = []
            for b in range(batch_size):
                adj_dense = adjacency[b]
                indices = torch.nonzero(adj_dense).t()
                values = adj_dense[indices[0], indices[1]]
                adj_sparse = torch.sparse_coo_tensor(indices, values, adj_dense.shape)
                adjs.append(adj_sparse)

            encoded_list = []
            for b in range(batch_size):
                single_input = node_features[b:b + 1]
                single_adj = [adjs[b]]
                single_encoded = self.encoder(single_input, single_adj)
                encoded_list.append(single_encoded.squeeze(0))

            encoded = torch.stack(encoded_list)
            encoded = encoded.mean(dim=1)
            encoded = self.feature_proj(encoded)
        else:
            encoded = self.encoder(node_features)
            encoded = self.feature_proj(encoded)

        logits = self.classifier(encoded)
        return logits


class DynamicMambaClassifier(nn.Module):
    def __init__(self, num_nodes, feat_dim, hidden_dim, num_classes):
        super().__init__()
        self.num_nodes = num_nodes
        self.feat_dim = feat_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        try:
            from selective_modeling.modules.graph_selective_modeling import Mamba

            self.encoder = Mamba(
                d_model=num_nodes,
                d_state=16,
                d_conv=4,
                expand=1,
                device=None,
            )
            self.use_mamba = True
            logger.info("Temporal Mamba encoder loaded for dynamic graphs")
        except ImportError as e:
            logger.warning(f"Temporal Mamba import failed: {e}, falling back to mean pooling")
            self.use_mamba = False

        self.layer_norm = nn.LayerNorm(num_nodes)
        self.proj = nn.Linear(num_nodes, hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, node_embeddings, adj_matrices, timestamps, edge_weights=None):
        _ = edge_weights
        device = next(self.parameters()).device
        B = len(node_embeddings)
        ts_list = [int(x.item()) for x in timestamps]

        logits_batch = []
        edge_losses_all = []
        inter_losses = []

        for b in range(B):
            ts = ts_list[b]
            ne_list = [x.to(device) for x in node_embeddings[b][:ts]]
            if len(ne_list) == 0:
                ne_list = [node_embeddings[b][0].to(device)]
                ts = 1

            stack_feats = torch.stack(ne_list, dim=0)
            scalar_seq = stack_feats.mean(dim=-1)

            events = []
            adjs = []
            for t in range(ts):
                edge_containers = adj_matrices[b][t]
                union_dense = torch.zeros(self.num_nodes, self.num_nodes, device=device)
                for edges in edge_containers:
                    edge_index = edges.to(device)
                    if edge_index.numel() == 0:
                        continue
                    rows, cols = edge_index
                    union_dense[rows, cols] = 1.0
                    union_dense[cols, rows] = 1.0
                idx = torch.nonzero(union_dense, as_tuple=False).t()
                sparse_adj = torch.sparse_coo_tensor(
                    idx,
                    torch.ones(idx.shape[1], device=device),
                    (self.num_nodes, self.num_nodes),
                )
                adjs.append(sparse_adj)
                events.append((t, t))

            if self.use_mamba and len(adjs) > 0:
                inp = scalar_seq.unsqueeze(-1)
                inp = inp.permute(2, 0, 1)
                out = self.encoder(inp, adjs)
                out = out.squeeze(0)
                out = self.layer_norm(out)
                pooled = out.mean(dim=0)
            else:
                pooled = scalar_seq.mean(dim=0)

            feat = self.proj(pooled)
            logit = self.classifier(feat)
            logits_batch.append(logit)
            inter_losses.append(torch.tensor(0.0, device=device))

        logits = torch.stack(logits_batch, dim=0)
        inter_loss = torch.mean(torch.stack(inter_losses)) if inter_losses else torch.tensor(0.0, device=device)
        return logits, edge_losses_all, inter_loss


def load_hcp_data(subject_id="100307", task_type="wm", data_root="data"):
    data_path = Path(data_root)
    ts_path = data_path / f"cache/task-{task_type}/{subject_id}_task-{task_type}_timeseries.pt"
    task_path = Path(f"asset/hcp_taskrest_{task_type.upper()}.csv")

    if not ts_path.exists():
        raise FileNotFoundError(f"HCP timeseries not found: {ts_path}")
    if not task_path.exists():
        raise FileNotFoundError(f"HCP task design CSV not found: {task_path}")

    timeseries = torch.load(ts_path)
    task_design = pd.read_csv(task_path)

    logger.info(
        f"Loaded HCP data subject={subject_id}, task={task_type}, "
        f"timeseries_shape={getattr(timeseries, 'shape', None)}, "
        f"task_design_shape={task_design.shape}"
    )

    return timeseries, task_design


def load_abide_covariates(csv_path: str, subject_column: str):
    df = pd.read_csv(csv_path)
    needed_cols = ["AGE_AT_SCAN", "SEX", "func_mean_fd"]
    for col in needed_cols:
        if col not in df.columns:
            raise ValueError(f"Column {col} not found in {csv_path}")
    if subject_column not in df.columns:
        raise ValueError(f"Subject column {subject_column} not found in {csv_path}")
    covariates = {}
    for _, row in df.iterrows():
        sid_raw = row[subject_column]
        if pd.isna(sid_raw):
            continue
        if isinstance(sid_raw, (int, float)) and not pd.isna(sid_raw):
            sid_key = str(int(sid_raw))
        else:
            sid_key = str(sid_raw)
        age = row["AGE_AT_SCAN"]
        sex = row["SEX"]
        fd = row["func_mean_fd"]
        if pd.isna(age) or pd.isna(sex) or pd.isna(fd):
            continue
        covariates[sid_key] = np.array([float(age), float(sex), float(fd)], dtype=float)
    return covariates


def compute_subject_feature_from_pt(path: Path):
    d = torch.load(path, map_location="cpu")
    node_embeddings = d["node_embeddings"]
    ts = int(d["timestamp"])
    ne_list = node_embeddings[:ts]
    all_feats = torch.cat([x.reshape(-1, x.shape[-1]) for x in ne_list], dim=0)
    subj_feat = all_feats.mean(dim=0)
    label_raw = d["label"]
    if torch.is_tensor(label_raw):
        label_val = int(label_raw.item())
    else:
        label_val = int(label_raw)
    sid = d.get("subject_id", path.stem)
    return subj_feat.numpy(), label_val, str(sid)


def run_site_residual_baseline_single(
    args,
    config,
    dataset: CachedGraphDataset,
    all_indices,
    labels_all,
    groups_all,
    device,
):
    if args.abide_csv is None:
        raise ValueError("abide-csv must be provided when using site-debias-mode residual baseline")
    cov_map = load_abide_covariates(args.abide_csv, args.abide_subject_column)

    if groups_all is not None:
        splitter_outer = GroupShuffleSplit(n_splits=1, train_size=0.6, test_size=0.4, random_state=42)
        train_rel, temp_rel = next(splitter_outer.split(range(len(all_indices)), labels_all, groups_all))
    else:
        splitter_outer = StratifiedShuffleSplit(n_splits=1, train_size=0.6, test_size=0.4, random_state=42)
        train_rel, temp_rel = next(splitter_outer.split(range(len(all_indices)), labels_all))
    train_idx = [all_indices[i] for i in train_rel]
    temp_idx = [all_indices[i] for i in temp_rel]

    temp_labels = [labels_all[i] for i in temp_rel]
    if groups_all is not None:
        temp_groups = [groups_all[i] for i in temp_rel]
        splitter_inner = GroupShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
        val_rel_idx, test_rel_idx = next(splitter_inner.split(range(len(temp_idx)), temp_labels, temp_groups))
    else:
        splitter_inner = StratifiedShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
        val_rel_idx, test_rel_idx = next(splitter_inner.split(range(len(temp_idx)), temp_labels))
    val_idx = [temp_idx[i] for i in val_rel_idx]
    test_idx = [temp_idx[i] for i in test_rel_idx]

    logger.info(f"[SPLIT] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")

    train_paths = [dataset.pt_files[i] for i in train_idx]
    val_paths = [dataset.pt_files[i] for i in val_idx]
    test_paths = [dataset.pt_files[i] for i in test_idx]

    feats_train_list = []
    cov_train_list = []
    y_train_list = []
    for p in train_paths:
        feat, lbl, sid = compute_subject_feature_from_pt(p)
        sid_key = str(sid)
        if sid_key not in cov_map:
            raise ValueError(f"Covariates not found for subject {sid_key} in {args.abide_csv}")
        feats_train_list.append(feat)
        cov_train_list.append(cov_map[sid_key])
        y_train_list.append(lbl)

    feats_val_list = []
    cov_val_list = []
    y_val_list = []
    for p in val_paths:
        feat, lbl, sid = compute_subject_feature_from_pt(p)
        sid_key = str(sid)
        if sid_key not in cov_map:
            raise ValueError(f"Covariates not found for subject {sid_key} in {args.abide_csv}")
        feats_val_list.append(feat)
        cov_val_list.append(cov_map[sid_key])
        y_val_list.append(lbl)

    feats_test_list = []
    cov_test_list = []
    y_test_list = []
    for p in test_paths:
        feat, lbl, sid = compute_subject_feature_from_pt(p)
        sid_key = str(sid)
        if sid_key not in cov_map:
            raise ValueError(f"Covariates not found for subject {sid_key} in {args.abide_csv}")
        feats_test_list.append(feat)
        cov_test_list.append(cov_map[sid_key])
        y_test_list.append(lbl)

    X_train = np.stack(feats_train_list, axis=0)
    C_train = np.stack(cov_train_list, axis=0)
    y_train = np.array(y_train_list, dtype=int)

    X_val = np.stack(feats_val_list, axis=0)
    C_val = np.stack(cov_val_list, axis=0)
    y_val = np.array(y_val_list, dtype=int)

    X_test = np.stack(feats_test_list, axis=0)
    C_test = np.stack(cov_test_list, axis=0)
    y_test = np.array(y_test_list, dtype=int)

    logger.info(f"[BASELINE-RESID] train label dist = {Counter(y_train.tolist())}")
    logger.info(f"[BASELINE-RESID] val   label dist = {Counter(y_val.tolist())}")
    logger.info(f"[BASELINE-RESID] test  label dist = {Counter(y_test.tolist())}")

    reg = LinearRegression()
    reg.fit(C_train, X_train)

    X_train_resid = X_train - reg.predict(C_train)
    X_val_resid = X_val - reg.predict(C_val)
    X_test_resid = X_test - reg.predict(C_test)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_resid, y_train)

    prob_val = clf.predict_proba(X_val_resid)[:, 1]
    pred_val = (prob_val >= 0.5).astype(int)
    prob_test = clf.predict_proba(X_test_resid)[:, 1]
    pred_test = (prob_test >= 0.5).astype(int)

    bal_acc_val = balanced_accuracy_score(y_val, pred_val)
    bal_acc_test = balanced_accuracy_score(y_test, pred_test)
    logger.info(f"[BASELINE-RESID] Val balanced accuracy = {bal_acc_val:.4f}")
    logger.info(f"[BASELINE-RESID] Test balanced accuracy = {bal_acc_test:.4f}")

    unique_val = sorted(set(y_val.tolist()))
    unique_test = sorted(set(y_test.tolist()))
    if len(unique_val) >= 2:
        auc_val = roc_auc_score(y_val, prob_val)
        logger.info(f"[BASELINE-RESID] Val AUC = {auc_val:.4f}")
    else:
        logger.warning(f"[BASELINE-RESID] Val AUC undefined, labels={unique_val}")
    if len(unique_test) >= 2:
        auc_test = roc_auc_score(y_test, prob_test)
        logger.info(f"[BASELINE-RESID] Test AUC = {auc_test:.4f}")
    else:
        logger.warning(f"[BASELINE-RESID] Test AUC undefined, labels={unique_test}")

    torch.save(
        {
            "config": config,
            "cache_meta": dataset.meta,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx,
            "bal_acc_val": bal_acc_val,
            "bal_acc_test": bal_acc_test,
        },
        Path(args.output_dir) / "results_single_baseline_resid.pth",
    )
    logger.info(f"Saved results_single_baseline_resid.pth -> {args.output_dir}")


def run_site_residual_baseline_kfold(
    args,
    config,
    dataset: CachedGraphDataset,
    all_indices,
    labels_all,
    groups_all,
    device,
):
    if args.abide_csv is None:
        raise ValueError("abide-csv must be provided when using site-debias-mode residual baseline")
    cov_map = load_abide_covariates(args.abide_csv, args.abide_subject_column)

    if groups_all is not None:
        splitter_kfold = GroupKFold(n_splits=args.num_folds)
        split_iterator = splitter_kfold.split(range(len(all_indices)), labels_all, groups_all)
    else:
        splitter_kfold = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=42)
        split_iterator = splitter_kfold.split(range(len(all_indices)), labels_all)

    fold_results = []
    for fold, (train_val_rel, test_rel) in enumerate(split_iterator):
        logger.info(f"[KFOLD-BASELINE-RESID] Fold {fold + 1}/{args.num_folds}")

        train_val_idx = [all_indices[i] for i in train_val_rel]
        test_idx = [all_indices[i] for i in test_rel]

        train_val_labels = [labels_all[i] for i in train_val_rel]
        sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=fold + 1)
        train_rel_idx, val_rel_idx = next(sss_inner.split(range(len(train_val_idx)), train_val_labels))
        train_idx = [train_val_idx[i] for i in train_rel_idx]
        val_idx = [train_val_idx[i] for i in val_rel_idx]

        train_paths = [dataset.pt_files[i] for i in train_idx]
        val_paths = [dataset.pt_files[i] for i in val_idx]
        test_paths = [dataset.pt_files[i] for i in test_idx]

        feats_train_list = []
        cov_train_list = []
        y_train_list = []
        for p in train_paths:
            feat, lbl, sid = compute_subject_feature_from_pt(p)
            sid_key = str(sid)
            if sid_key not in cov_map:
                raise ValueError(f"Covariates not found for subject {sid_key} in {args.abide_csv}")
            feats_train_list.append(feat)
            cov_train_list.append(cov_map[sid_key])
            y_train_list.append(lbl)

        feats_val_list = []
        cov_val_list = []
        y_val_list = []
        for p in val_paths:
            feat, lbl, sid = compute_subject_feature_from_pt(p)
            sid_key = str(sid)
            if sid_key not in cov_map:
                raise ValueError(f"Covariates not found for subject {sid_key} in {args.abide_csv}")
            feats_val_list.append(feat)
            cov_val_list.append(cov_map[sid_key])
            y_val_list.append(lbl)

        feats_test_list = []
        cov_test_list = []
        y_test_list = []
        for p in test_paths:
            feat, lbl, sid = compute_subject_feature_from_pt(p)
            sid_key = str(sid)
            if sid_key not in cov_map:
                raise ValueError(f"Covariates not found for subject {sid_key} in {args.abide_csv}")
            feats_test_list.append(feat)
            cov_test_list.append(cov_map[sid_key])
            y_test_list.append(lbl)

        X_train = np.stack(feats_train_list, axis=0)
        C_train = np.stack(cov_train_list, axis=0)
        y_train = np.array(y_train_list, dtype=int)

        X_val = np.stack(feats_val_list, axis=0)
        C_val = np.stack(cov_val_list, axis=0)
        y_val = np.array(y_val_list, dtype=int)

        X_test = np.stack(feats_test_list, axis=0)
        C_test = np.stack(cov_test_list, axis=0)
        y_test = np.array(y_test_list, dtype=int)

        logger.info(f"[FOLD {fold + 1} BASELINE-RESID] train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
        logger.info(f"[FOLD {fold + 1} BASELINE-RESID TRAIN] label dist = {Counter(y_train.tolist())}")
        logger.info(f"[FOLD {fold + 1} BASELINE-RESID VAL]   label dist = {Counter(y_val.tolist())}")
        logger.info(f"[FOLD {fold + 1} BASELINE-RESID TEST]  label dist = {Counter(y_test.tolist())}")

        reg = LinearRegression()
        reg.fit(C_train, X_train)

        X_train_resid = X_train - reg.predict(C_train)
        X_val_resid = X_val - reg.predict(C_val)
        X_test_resid = X_test - reg.predict(C_test)

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_resid, y_train)

        prob_val = clf.predict_proba(X_val_resid)[:, 1]
        pred_val = (prob_val >= 0.5).astype(int)
        prob_test = clf.predict_proba(X_test_resid)[:, 1]
        pred_test = (prob_test >= 0.5).astype(int)

        bal_acc_val = balanced_accuracy_score(y_val, pred_val)
        bal_acc_test = balanced_accuracy_score(y_test, pred_test)

        unique_val = sorted(set(y_val.tolist()))
        unique_test = sorted(set(y_test.tolist()))
        if len(unique_val) >= 2:
            auc_val = roc_auc_score(y_val, prob_val)
        else:
            auc_val = None
            logger.warning(f"[FOLD {fold + 1} BASELINE-RESID] Val AUC undefined, labels={unique_val}")
        if len(unique_test) >= 2:
            auc_test = roc_auc_score(y_test, prob_test)
        else:
            auc_test = None
            logger.warning(f"[FOLD {fold + 1} BASELINE-RESID] Test AUC undefined, labels={unique_test}")

        logger.info(f"[FOLD {fold + 1} BASELINE-RESID] Val balanced accuracy = {bal_acc_val:.4f}")
        logger.info(f"[FOLD {fold + 1} BASELINE-RESID] Test balanced accuracy = {bal_acc_test:.4f}")
        if auc_val is not None:
            logger.info(f"[FOLD {fold + 1} BASELINE-RESID] Val AUC = {auc_val:.4f}")
        if auc_test is not None:
            logger.info(f"[FOLD {fold + 1} BASELINE-RESID] Test AUC = {auc_test:.4f}")

        fold_results.append(
            {
                "fold": fold + 1,
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx,
                "bal_acc_val": bal_acc_val,
                "bal_acc_test": bal_acc_test,
                "auc_val": auc_val,
                "auc_test": auc_test,
            }
        )

    test_bal_accs = [fr["bal_acc_test"] for fr in fold_results]
    mean_bal_acc = sum(test_bal_accs) / max(1, len(test_bal_accs))
    logger.info(f"✅ K-Fold mean test balanced accuracy (baseline-resid): {mean_bal_acc:.2%}")

    torch.save(
        {
            "config": config,
            "cache_meta": dataset.meta,
            "fold_results": fold_results,
            "mean_test_balanced_accuracy": mean_bal_acc,
        },
        Path(args.output_dir) / "results_kfold_baseline_resid.pth",
    )
    logger.info(f"Saved results_kfold_baseline_resid.pth -> {args.output_dir}")


# =========================================================
# Train / Eval
# =========================================================
def evaluate(model, loader, device, criterion=None, return_details=False):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    preds_all = []
    labels_all = []
    probs_all = []

    site_indices_all = []

    with torch.no_grad():
        for batch in loader:
            outputs, _, _ = model(
                batch["node_embeddings"],
                batch["adj_matrices"],
                batch["timestamps"].to(device),
                edge_weights=batch.get("edge_weights"),
            )
            labels = batch["label"].to(device)
            probs = torch.softmax(outputs, dim=1)

            preds = outputs.argmax(dim=1)

            preds_all.extend(preds.cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
            if probs.shape[1] >= 2:
                probs_all.extend(probs[:, 1].detach().cpu().tolist())

            if "site_index" in batch:
                site_indices_all.extend(batch["site_index"].cpu().tolist())

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            if criterion:
                total_loss += criterion(outputs, labels).item()

    logger.info(f"[EVAL] pred dist  = {Counter(preds_all)}")
    logger.info(f"[EVAL] label dist = {Counter(labels_all)}")

    if site_indices_all:
        by_site = {}
        for p, y, s in zip(preds_all, labels_all, site_indices_all):
            if s not in by_site:
                by_site[s] = {"correct": 0, "total": 0}
            by_site[s]["correct"] += int(p == y)
            by_site[s]["total"] += 1
        site_acc = {s: (v["correct"] / max(1, v["total"])) for s, v in by_site.items()}
        logger.info(f"[EVAL] site-wise acc = {site_acc}")

    avg_loss = total_loss / max(1, len(loader))
    acc = correct / max(1, total)

    bal_acc = None
    auc = None
    if len(labels_all) > 0:
        unique_labels = sorted(set(labels_all))
        if len(unique_labels) >= 2:
            try:
                bal_acc = balanced_accuracy_score(labels_all, preds_all)
                logger.info(f"[EVAL] balanced accuracy = {bal_acc:.4f}")
            except Exception as e:
                logger.warning(f"[EVAL] failed to compute balanced accuracy: {e}")
            if len(probs_all) == len(labels_all):
                try:
                    auc = roc_auc_score(labels_all, probs_all)
                    logger.info(f"[EVAL] AUC = {auc:.4f}")
                except Exception as e:
                    logger.warning(f"[EVAL] failed to compute AUC: {e}")
        else:
            logger.warning(f"[EVAL] only one class present in labels {unique_labels}, balanced accuracy/AUC not well-defined")

    if return_details:
        return avg_loss, acc, labels_all, probs_all
    return avg_loss, acc



def train(model, train_loader, val_loader, device, num_epochs=30, save_model_path="best_redgsl_model.pth", class_weights=None):
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=3, factor=0.5, min_lr=1e-6
    )

    stopper = early_stopping(
        patience=8,
        save_model_path=save_model_path,
        model_name="REDGSL"
    )

    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(num_epochs):
        model.train()
        train_loss, correct, total = 0.0, 0, 0

        for batch in train_loader:
            optimizer.zero_grad()

            outputs, edge_losses, inter_loss = model(
                batch["node_embeddings"],
                batch["adj_matrices"],
                batch["timestamps"].to(device),
                edge_weights=batch.get("edge_weights"),
            )
            labels = batch["label"].to(device)

            cls_loss = criterion(outputs, labels)

            edge_loss_weight = 0.0
            inter_loss_weight = 0.0
            if isinstance(edge_losses, list) and len(edge_losses) > 0:
                # edge_losses: 长度为 B 的列表，每个元素是该样本的 link_loss_ 列表
                edge_loss_tensors = []
                for es in edge_losses:
                    if isinstance(es, list):
                        for e in es:
                            if torch.is_tensor(e):
                                edge_loss_tensors.append(e)
                    elif torch.is_tensor(es):
                        edge_loss_tensors.append(es)
                if len(edge_loss_tensors) > 0:
                    total_edge_loss = torch.mean(torch.stack(edge_loss_tensors))
                else:
                    total_edge_loss = torch.tensor(0.0, device=outputs.device)
            else:
                total_edge_loss = torch.tensor(0.0, device=outputs.device)

            loss = cls_loss + edge_loss_weight * total_edge_loss + inter_loss_weight * inter_loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            train_loss += cls_loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = correct / max(1, total)
        val_loss, val_acc = evaluate(model, val_loader, device, criterion)

        history["train_loss"].append(train_loss / max(1, len(train_loader)))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logger.info(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {history['train_loss'][-1]:.4f} | Train Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2%}"
        )

        if stopper.step([("val_loss", val_loss, False), ("val_acc", val_acc, True)], model):
            logger.info("Early stopping triggered")
            break

        scheduler.step(val_loss)

    stopper.load_checkpoint(model, map_location=device)
    return history


# =========================================================
# Args
# =========================================================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--graph-cache-dir", type=str, required=True,
                   help="cache folder containing *.pt (NO F1 suffix needed)")
    p.add_argument("--output-dir", type=str, default="results/redgsl_run")
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-epochs", type=int, default=30)
    p.add_argument("--num-heads", type=int, default=2)
    p.add_argument("--nb-random-features", type=int, default=32)
    p.add_argument("--model-type", type=str, default="redgsl",
                   choices=["redgsl", "baseline", "baseline_resid", "mamba"])
    p.add_argument("--cv-mode", type=str, default="single", choices=["single", "kfold"])
    p.add_argument("--num-folds", type=int, default=5)
    p.add_argument("--include-sites", type=str, default=None)
    p.add_argument("--exclude-sites", type=str, default=None)
    p.add_argument("--site-debias-mode", type=str, default="none", choices=["none", "residual"])
    p.add_argument("--abide-csv", type=str, default=None)
    p.add_argument("--abide-subject-column", type=str, default="subject")
    p.add_argument("--use-spe", action="store_true", help="Use SPE (ICLR 2024) as structural positional encoding.")
    p.add_argument("--spe-dim", type=int, default=32)
    p.add_argument("--num-eig", type=int, default=16)
    p.add_argument("--num-psi", type=int, default=4)
    p.add_argument("--rho-hidden", type=int, default=64)
    p.add_argument("--psi-hidden", type=int, default=32, help="Hidden width in each SPE ψ network.")
    p.add_argument(
        "--spe-laplacian-self-loop",
        action="store_true",
        help="Add I to adjacency before normalized Laplacian (default: off).",
    )
    p.add_argument(
        "--spe-keep-negative-pearson",
        action="store_true",
        help="Keep negative Pearson edge weights for SPE (default: clamp to 0 before building adj).",
    )
    p.add_argument(
        "--spe-abs-weight",
        action="store_true",
        help="Use absolute edge weights for SPE adjacency (see utils/spe.py use_abs_weight).",
    )
    p.add_argument(
        "--spe-no-skip-first-eig",
        action="store_true",
        help="Do not drop the first Laplacian eigenvector in SPE.",
    )
    p.add_argument(
        "--encoder-pretrain-path",
        type=str,
        default=None,
        help="Checkpoint from pretrain_gmae.py (loads encoder.* and optional brain_spe.*).",
    )
    return p.parse_args()


# =========================================================
# Main
# =========================================================
def main():
    args = parse_args()
    config = vars(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    dataset = CachedGraphDataset(args.graph_cache_dir)

    all_indices = list(range(len(dataset)))
    labels_all = [dataset[i]["label"].item() for i in all_indices]

    include_sites = None
    exclude_sites = None
    if args.include_sites is not None:
        include_sites = set(int(x) for x in args.include_sites.split(",") if x.strip() != "")
    if args.exclude_sites is not None:
        exclude_sites = set(int(x) for x in args.exclude_sites.split(",") if x.strip() != "")

    if include_sites is not None or exclude_sites is not None:
        if dataset.sites is None:
            logger.warning("Site filtering requested but no site information in cache; ignoring filters.")
        else:
            selected = []
            for i, s in enumerate(dataset.sites):
                keep = True
                if include_sites is not None and s not in include_sites:
                    keep = False
                if exclude_sites is not None and s in exclude_sites:
                    keep = False
                if keep:
                    selected.append(i)
            if not selected:
                raise RuntimeError("No samples left after site filtering, please relax include/exclude-sites.")
            labels_all = [labels_all[i] for i in selected]
            all_indices = selected
            logger.info(f"[SITE FILTER] kept {len(all_indices)} samples out of {len(dataset)}")

    groups_all = None

    if args.model_type == "baseline_resid" and args.site_debias_mode != "residual":
        args.site_debias_mode = "residual"
        logger.info("model-type baseline_resid detected, overriding site-debias-mode to 'residual'")

    if args.model_type == "baseline_resid":
        if args.cv_mode == "single":
            run_site_residual_baseline_single(
                args,
                config,
                dataset,
                all_indices,
                labels_all,
                groups_all,
                device,
            )
        else:
            run_site_residual_baseline_kfold(
                args,
                config,
                dataset,
                all_indices,
                labels_all,
                groups_all,
                device,
            )
        return

    if args.cv_mode == "single":
        if groups_all is not None:
            splitter_outer = GroupShuffleSplit(n_splits=1, train_size=0.6, test_size=0.4, random_state=42)
            train_rel, temp_rel = next(splitter_outer.split(range(len(all_indices)), labels_all, groups_all))
        else:
            splitter_outer = StratifiedShuffleSplit(n_splits=1, train_size=0.6, test_size=0.4, random_state=42)
            train_rel, temp_rel = next(splitter_outer.split(range(len(all_indices)), labels_all))
        train_idx = [all_indices[i] for i in train_rel]
        temp_idx = [all_indices[i] for i in temp_rel]

        temp_labels = [labels_all[i] for i in temp_rel]
        if groups_all is not None:
            temp_groups = [groups_all[i] for i in temp_rel]
            splitter_inner = GroupShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
            val_rel_idx, test_rel_idx = next(splitter_inner.split(range(len(temp_idx)), temp_labels, temp_groups))
        else:
            splitter_inner = StratifiedShuffleSplit(n_splits=1, train_size=0.5, test_size=0.5, random_state=42)
            val_rel_idx, test_rel_idx = next(splitter_inner.split(range(len(temp_idx)), temp_labels))
        val_idx = [temp_idx[i] for i in val_rel_idx]
        test_idx = [temp_idx[i] for i in test_rel_idx]

        train_set = Subset(dataset, train_idx)
        val_set = Subset(dataset, val_idx)
        test_set = Subset(dataset, test_idx)

        logger.info(f"[SPLIT] train={len(train_set)} val={len(val_set)} test={len(test_set)}")

        train_labels = [dataset[i]["label"].item() for i in train_idx]
        val_labels = [dataset[i]["label"].item() for i in val_idx]
        test_labels = [dataset[i]["label"].item() for i in test_idx]

        logger.info(f"[TRAIN] label dist = {Counter(train_labels)}")
        logger.info(f"[VAL]   label dist = {Counter(val_labels)}")
        logger.info(f"[TEST]  label dist = {Counter(test_labels)}")

        if args.model_type == "redgsl":
            model = REDGSL_Classifier(
                num_nodes=dataset.num_nodes,
                feat_dim=dataset.feat_dim,
                hidden_dim=args.hidden_dim,
                num_classes=2,
                num_heads=args.num_heads,
                nb_random_features=args.nb_random_features,
                use_spe=args.use_spe,
                spe_dim=args.spe_dim,
                num_eig=args.num_eig,
                num_psi=args.num_psi,
                rho_hidden=args.rho_hidden,
                psi_hidden=args.psi_hidden,
                spe_add_laplacian_self_loop=args.spe_laplacian_self_loop,
                spe_clip_pearson_negative=not args.spe_keep_negative_pearson,
                spe_use_abs_weight=args.spe_abs_weight,
                spe_skip_first_eig=not args.spe_no_skip_first_eig,
            ).to(device)
            if args.encoder_pretrain_path:
                load_redgsl_pretrained_encoder(model, args.encoder_pretrain_path, device)
        elif args.model_type == "mamba":
            model = DynamicMambaClassifier(
                num_nodes=dataset.num_nodes,
                feat_dim=dataset.feat_dim,
                hidden_dim=args.hidden_dim,
                num_classes=2,
            ).to(device)
        else:
            model = BaselineClassifier(
                feat_dim=dataset.feat_dim,
                hidden_dim=args.hidden_dim,
                num_classes=2
            ).to(device)

        num_classes = 2
        class_counts = Counter(train_labels)
        class_weights = []
        for c in range(num_classes):
            count = class_counts.get(c, 0)
            if count > 0:
                class_weights.append(len(train_labels) / (num_classes * count))
            else:
                class_weights.append(0.0)
        class_weights = torch.tensor(class_weights, dtype=torch.float32)

        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_dynamic_graph)
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_dynamic_graph)
        test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_dynamic_graph)

        best_model_path = str(Path(args.output_dir) / "best_model_single.pth")
        history = train(
            model,
            train_loader,
            val_loader,
            device,
            num_epochs=args.num_epochs,
            save_model_path=best_model_path,
            class_weights=class_weights,
        )
        _, test_acc, test_labels_all, test_probs_all = evaluate(model, test_loader, device, return_details=True)

        logger.info(f"✅ Final test accuracy: {test_acc:.2%}")

        test_labels_np = np.array(test_labels_all, dtype=int)
        test_probs_np = np.array(test_probs_all, dtype=float) if len(test_probs_all) == len(test_labels_all) else None
        test_auc = None
        test_fpr = None
        test_tpr = None
        if test_probs_np is not None:
            unique_test = sorted(set(test_labels_np.tolist()))
            if len(unique_test) >= 2:
                fpr, tpr, _ = roc_curve(test_labels_np, test_probs_np, pos_label=1)
                test_auc = auc(fpr, tpr)
                test_fpr = fpr
                test_tpr = tpr
                logger.info(f"Single-split test AUC = {test_auc:.4f}")

        torch.save({
            "config": config,
            "history": history,
            "test_accuracy": test_acc,
            "test_auc": test_auc,
            "test_roc_fpr": test_fpr,
            "test_roc_tpr": test_tpr,
            "cache_meta": dataset.meta,
            "indices": {
                "train_idx": train_idx,
                "val_idx": val_idx,
                "test_idx": test_idx
            }
        }, Path(args.output_dir) / "results_single.pth")

        logger.info(f"Saved results_single.pth -> {args.output_dir}")
    else:
        if groups_all is not None:
            splitter_kfold = GroupKFold(n_splits=args.num_folds)
            split_iterator = splitter_kfold.split(range(len(all_indices)), labels_all, groups_all)
        else:
            splitter_kfold = StratifiedKFold(n_splits=args.num_folds, shuffle=True, random_state=42)
            split_iterator = splitter_kfold.split(range(len(all_indices)), labels_all)
        fold_results = []

        for fold, (train_val_rel, test_rel) in enumerate(split_iterator):
            logger.info(f"[KFOLD] Fold {fold + 1}/{args.num_folds}")

            train_val_idx = [all_indices[i] for i in train_val_rel]
            test_idx = [all_indices[i] for i in test_rel]

            train_val_labels = [labels_all[i] for i in train_val_rel]
            sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=fold + 1)
            train_rel_idx, val_rel_idx = next(sss_inner.split(range(len(train_val_idx)), train_val_labels))
            train_idx = [train_val_idx[i] for i in train_rel_idx]
            val_idx = [train_val_idx[i] for i in val_rel_idx]

            train_set = Subset(dataset, train_idx)
            val_set = Subset(dataset, val_idx)
            test_set = Subset(dataset, test_idx)

            train_labels = [dataset[i]["label"].item() for i in train_idx]
            val_labels = [dataset[i]["label"].item() for i in val_idx]
            test_labels = [dataset[i]["label"].item() for i in test_idx]

            logger.info(f"[FOLD {fold + 1}] train={len(train_set)} val={len(val_set)} test={len(test_set)}")
            logger.info(f"[FOLD {fold + 1} TRAIN] label dist = {Counter(train_labels)}")
            logger.info(f"[FOLD {fold + 1} VAL]   label dist = {Counter(val_labels)}")
            logger.info(f"[FOLD {fold + 1} TEST]  label dist = {Counter(test_labels)}")

            num_classes = 2
            class_counts = Counter(train_labels)
            class_weights = []
            for c in range(num_classes):
                count = class_counts.get(c, 0)
                if count > 0:
                    class_weights.append(len(train_labels) / (num_classes * count))
                else:
                    class_weights.append(0.0)
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

            if args.model_type == "redgsl":
                model = REDGSL_Classifier(
                    num_nodes=dataset.num_nodes,
                    feat_dim=dataset.feat_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=2,
                    num_heads=args.num_heads,
                    nb_random_features=args.nb_random_features,
                    use_spe=args.use_spe,
                    spe_dim=args.spe_dim,
                    num_eig=args.num_eig,
                    num_psi=args.num_psi,
                    rho_hidden=args.rho_hidden,
                    psi_hidden=args.psi_hidden,
                    spe_add_laplacian_self_loop=args.spe_laplacian_self_loop,
                    spe_clip_pearson_negative=not args.spe_keep_negative_pearson,
                    spe_use_abs_weight=args.spe_abs_weight,
                    spe_skip_first_eig=not args.spe_no_skip_first_eig,
                ).to(device)
                if args.encoder_pretrain_path:
                    load_redgsl_pretrained_encoder(model, args.encoder_pretrain_path, device)
            elif args.model_type == "mamba":
                model = DynamicMambaClassifier(
                    num_nodes=dataset.num_nodes,
                    feat_dim=dataset.feat_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=2,
                ).to(device)
            else:
                model = BaselineClassifier(
                    feat_dim=dataset.feat_dim,
                    hidden_dim=args.hidden_dim,
                    num_classes=2
                ).to(device)

            train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn_dynamic_graph)
            val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_dynamic_graph)
            test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn_dynamic_graph)

            fold_dir = Path(args.output_dir) / f"fold_{fold + 1}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            best_model_path = str(fold_dir / "best_model.pth")

            history = train(
                model,
                train_loader,
                val_loader,
                device,
                num_epochs=args.num_epochs,
                save_model_path=best_model_path,
                class_weights=class_weights,
            )
            _, test_acc, fold_test_labels, fold_test_probs = evaluate(model, test_loader, device, return_details=True)

            logger.info(f"[FOLD {fold + 1}] test accuracy: {test_acc:.2%}")
            fold_results.append({
                "fold": fold + 1,
                "test_accuracy": test_acc,
                "history": history,
                "test_labels": fold_test_labels,
                "test_probs": fold_test_probs,
                "indices": {
                    "train_idx": train_idx,
                    "val_idx": val_idx,
                    "test_idx": test_idx
                }
            })

        test_accs = [fr["test_accuracy"] for fr in fold_results]
        mean_acc = sum(test_accs) / max(1, len(test_accs))
        logger.info(f"✅ K-Fold mean test accuracy: {mean_acc:.2%}")

        all_test_labels = []
        all_test_probs = []
        for fr in fold_results:
            if fr["test_probs"] is None:
                continue
            if len(fr["test_probs"]) != len(fr["test_labels"]):
                continue
            all_test_labels.extend(fr["test_labels"])
            all_test_probs.extend(fr["test_probs"])

        kfold_auc = None
        kfold_fpr = None
        kfold_tpr = None
        if all_test_labels and all_test_probs and len(all_test_labels) == len(all_test_probs):
            labels_np = np.array(all_test_labels, dtype=int)
            probs_np = np.array(all_test_probs, dtype=float)
            unique_labels = sorted(set(labels_np.tolist()))
            if len(unique_labels) >= 2:
                fpr, tpr, _ = roc_curve(labels_np, probs_np, pos_label=1)
                kfold_auc = auc(fpr, tpr)
                kfold_fpr = fpr
                kfold_tpr = tpr
                logger.info(f"K-Fold aggregated test AUC = {kfold_auc:.4f}")

        torch.save({
            "config": config,
            "cache_meta": dataset.meta,
            "fold_results": fold_results,
            "kfold_mean_test_accuracy": mean_acc,
            "kfold_test_auc": kfold_auc,
            "kfold_test_roc_fpr": kfold_fpr,
            "kfold_test_roc_tpr": kfold_tpr,
        }, Path(args.output_dir) / "results_kfold.pth")

        torch.save({
            "config": config,
            "fold_results": fold_results,
            "mean_test_accuracy": mean_acc,
            "cache_meta": dataset.meta
        }, Path(args.output_dir) / "results_kfold.pth")

        logger.info(f"Saved results_kfold.pth -> {args.output_dir}")


if __name__ == "__main__":
    main()
