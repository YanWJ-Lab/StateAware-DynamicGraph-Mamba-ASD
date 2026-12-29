import argparse
import sys
from pathlib import Path
import torch
from sklearn.covariance import LedoitWolf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.dataset import ABIDEDataset, ADNIDataset, PPMIDataset, HCPDataset
from utils.connectivity import detect_hmm_segmentation, detect_cap_events_cluster


def fisher_z(r: torch.Tensor, eps: float = 1e-6):
    r = torch.clamp(r, -1 + eps, 1 - eps)
    return 0.5 * torch.log((1 + r) / (1 - r))


def topk_sparsify_adj(corr: torch.Tensor, topk: int, add_self_loop: bool = True):
    """
    TopK sparsify: for each node keep topk absolute values.
    Return: edge_index (2, E), edge_weight (E,)
    """
    N = corr.shape[0]
    if N == 0:
        return (
            torch.empty(2, 0, dtype=torch.long, device=corr.device),
            torch.empty(0, dtype=corr.dtype, device=corr.device),
        )

    abs_corr = corr.abs().clone()
    if N > 1:
        abs_corr.fill_diagonal_(float("-inf"))
        k = min(max(int(topk), 0), N - 1)
    else:
        k = 0

    mask = torch.zeros(N, N, dtype=torch.bool, device=corr.device)
    if k > 0:
        _, inds = torch.topk(abs_corr, k=k, dim=1)
        mask.scatter_(1, inds, True)

    # Functional connectivity is undirected; keep an edge if either endpoint
    # selected it among its strongest connections.
    mask = mask | mask.t()
    adj = torch.where(mask, corr, torch.zeros_like(corr))
    if add_self_loop:
        adj = adj.clone()
        adj.fill_diagonal_(1.0)

    edge_index = torch.nonzero(adj).t().contiguous()
    edge_weight = adj[edge_index[0], edge_index[1]].contiguous()
    return edge_index.long(), edge_weight


def compute_state_transition_matrix(state_sequence, n_states: int, device=None):
    trans = torch.zeros(n_states, n_states, dtype=torch.float32, device=device)
    if state_sequence is None or len(state_sequence) < 2:
        return trans
    for src, dst in zip(state_sequence[:-1], state_sequence[1:]):
        src_i = int(src)
        dst_i = int(dst)
        if 0 <= src_i < n_states and 0 <= dst_i < n_states:
            trans[src_i, dst_i] += 1.0
    row_sum = trans.sum(dim=1, keepdim=True).clamp_min(1.0)
    return trans / row_sum


def compute_corr(seg: torch.Tensor, conn_mode: str):
    if conn_mode == "pearson":
        corr = torch.corrcoef(seg.T)
        corr = torch.nan_to_num(corr, nan=0.0)
        return corr
    if conn_mode == "ledoit_wolf":
        lw = LedoitWolf().fit(seg.cpu().numpy())
        cov = torch.from_numpy(lw.covariance_).to(seg.device, seg.dtype)
        var = torch.diag(cov).clamp_min(1e-6)
        std = var.sqrt()
        denom = std.unsqueeze(0) * std.unsqueeze(1)
        denom = denom.clamp_min(1e-6)
        corr = cov / denom
        corr = torch.clamp(corr, -1.0, 1.0)
        corr = torch.nan_to_num(corr, nan=0.0)
        return corr
    raise ValueError("conn_mode must be pearson or ledoit_wolf")


def build_graphs(
    timeseries: torch.Tensor,
    mode: str,
    n_states: int,
    min_gap: int,
    cap_z: float,
    max_segments: int,
    topk: int,
    feat_mode: str = "mean_std",
    min_len_hmm: int = 3,
    min_len_cap: int = 2,
    network_ids: torch.Tensor | None = None,
    num_networks: int | None = None,
    conn_mode: str = "pearson"
):
    """
    Build graph sequence for one subject.
    Returns:
      node_embeddings: List[Tensor] each (N, feat_dim)
      adj_matrices: List[List[edge_index]] each (2,E)
      edge_weights: List[List[edge_weight]] each (E,)
      events: list[(s,e)]
      timestamp: int
      feat_dim: int
    """
    T_total = timeseries.shape[0]
    event_labels = None
    state_sequence = None
    if mode == "hmm":
        events, event_labels, state_sequence = detect_hmm_segmentation(
            timeseries,
            n_states=n_states,
            min_gap=min_gap,
            min_len=min_len_hmm,
            return_state_sequence=True
        )
    elif mode == "cap_cluster":
        events = detect_cap_events_cluster(
            timeseries,
            cap_z=cap_z,
            k_clusters=n_states,
            min_gap=min_gap,
            min_len=min_len_cap
        )
    else:
        raise ValueError("segmentation_mode must be hmm or cap_cluster")

    if max_segments > 0:
        events = events[:max_segments]
        if event_labels is not None:
            event_labels = event_labels[:max_segments]
    timestamp = len(events)

    N = timeseries.shape[1]
    node_embeddings = []
    adj_matrices = []
    edge_weights = []
    state_transition_matrix = compute_state_transition_matrix(
        state_sequence,
        n_states,
        device=timeseries.device
    ) if mode == "hmm" else None
    if feat_mode == "hmm_state_netfc":
        if mode != "hmm":
            raise ValueError("hmm_state_netfc feat_mode requires hmm segmentation_mode")
        if event_labels is None:
            raise ValueError("hmm_state_netfc requires event_labels from HMM segmentation")
        K = n_states
        state_total_time = torch.zeros(K, dtype=torch.float32, device=timeseries.device)
        state_event_count = torch.zeros(K, dtype=torch.float32, device=timeseries.device)
        state_trans_counts = torch.zeros(K, K, dtype=torch.float32, device=timeseries.device)
        for i in range(len(events) - 1):
            src = int(event_labels[i])
            dst = int(event_labels[i + 1])
            if 0 <= src < K and 0 <= dst < K:
                state_trans_counts[src, dst] += 1.0
        for (s, e), lbl in zip(events, event_labels):
            seg = timeseries[s:e+1]
            length = float(e - s + 1)
            if 0 <= lbl < K:
                state_total_time[lbl] += length
                state_event_count[lbl] += 1.0
            corr = compute_corr(seg, conn_mode=conn_mode)
            z = fisher_z(corr)
            edge_index, edge_weight = topk_sparsify_adj(z, topk=topk, add_self_loop=True)
            adj_matrices.append([edge_index])
            edge_weights.append([edge_weight])
        if K > 0:
            occ = torch.zeros(K, dtype=torch.float32, device=timeseries.device)
            dwell = torch.zeros(K, dtype=torch.float32, device=timeseries.device)
            for k in range(K):
                if T_total > 0:
                    occ[k] = state_total_time[k] / float(T_total)
                if state_event_count[k] > 0:
                    dwell[k] = state_total_time[k] / state_event_count[k]
            trans_rows = []
            for k in range(K):
                row = state_trans_counts[k]
                row_sum = row.sum()
                if row_sum > 0:
                    trans_rows.append(row / row_sum)
                else:
                    trans_rows.append(torch.zeros(K, dtype=torch.float32, device=timeseries.device))
            trans_mat = torch.stack(trans_rows, dim=0)
            subj_feat = torch.cat([occ, dwell, trans_mat.view(-1)], dim=0)
            for _ in events:
                node_feat = subj_feat.unsqueeze(0).repeat(N, 1)
                node_embeddings.append(node_feat)
        else:
            feat_dim = 2 * n_states + n_states * n_states
            while len(node_embeddings) < max_segments:
                node_embeddings.append(torch.zeros(N, feat_dim))
                adj_matrices.append([torch.empty(2, 0, dtype=torch.long)])
                edge_weights.append([torch.empty(0, dtype=torch.float32)])
            return {
                "node_embeddings": node_embeddings,
                "adj_matrices": adj_matrices,
                "edge_weights": edge_weights,
                "events": events,
                "event_labels": event_labels,
                "state_sequence": state_sequence,
                "state_transition_matrix": state_transition_matrix,
                "durations": [int(e - s + 1) for s, e in events],
                "timestamp": timestamp,
                "feat_dim": feat_dim
            }
    else:
        for s, e in events:
            seg = timeseries[s:e+1]
            corr = compute_corr(seg, conn_mode=conn_mode)
            z = fisher_z(corr)
            edge_index, edge_weight = topk_sparsify_adj(z, topk=topk, add_self_loop=True)
            adj_matrices.append([edge_index])
            edge_weights.append([edge_weight])
            if feat_mode == "mean":
                node_feat = seg.mean(dim=0).unsqueeze(-1)
            elif feat_mode == "mean_std":
                mean = seg.mean(dim=0)
                std = seg.std(dim=0)
                node_feat = torch.stack([mean, std], dim=1)
            elif feat_mode == "mean_std_topkconn":
                mean = seg.mean(dim=0)
                std = seg.std(dim=0)
                feat_topk = min(topk, N)
                abs_z = z.abs()
                _, inds = torch.topk(abs_z, k=feat_topk, dim=1)
                topk_vals = torch.gather(z, 1, inds)
                node_feat = torch.cat([mean.unsqueeze(1), std.unsqueeze(1), topk_vals], dim=1)
            elif feat_mode == "conn_profile":
                node_feat = z
            elif feat_mode == "mean_std_groupconn":
                mean = seg.mean(dim=0)
                std = seg.std(dim=0)
                num_groups = 8
                group_size = max(1, N // num_groups)
                group_feats = []
                for g in range(num_groups):
                    start = g * group_size
                    if g == num_groups - 1:
                        end = N
                    else:
                        end = min(N, (g + 1) * group_size)
                    if start >= N:
                        group_vals = torch.zeros(N, device=z.device)
                    else:
                        group_vals = z[:, start:end].mean(dim=1)
                    group_feats.append(group_vals.unsqueeze(1))
                group_feats = torch.cat(group_feats, dim=1)
                node_feat = torch.cat([mean.unsqueeze(1), std.unsqueeze(1), group_feats], dim=1)
            else:
                raise ValueError("feat_mode must be mean, mean_std, mean_std_topkconn, conn_profile or mean_std_groupconn")
            node_embeddings.append(node_feat)

    if len(node_embeddings) > 0:
        feat_dim = node_embeddings[0].shape[1]
    else:
        if feat_mode == "mean":
            feat_dim = 1
        elif feat_mode in ("mean_std", "mean_std_topkconn"):
            feat_dim = 2
        elif feat_mode == "conn_profile":
            feat_dim = N
        elif feat_mode == "mean_std_groupconn":
            feat_dim = 2 + 8
        elif feat_mode == "hmm_state_netfc":
            feat_dim = 2 * n_states + n_states * n_states
        else:
            feat_dim = 1
    while len(node_embeddings) < max_segments:
        node_embeddings.append(torch.zeros(N, feat_dim))
        adj_matrices.append([torch.empty(2, 0, dtype=torch.long)])
        edge_weights.append([torch.empty(0, dtype=torch.float32)])

    return {
        "node_embeddings": node_embeddings,
        "adj_matrices": adj_matrices,
        "edge_weights": edge_weights,
        "events": events,
        "event_labels": event_labels,
        "state_sequence": state_sequence,
        "state_transition_matrix": state_transition_matrix,
        "durations": [int(e - s + 1) for s, e in events],
        "timestamp": timestamp,
        "feat_dim": feat_dim
    }


def get_base_dataset(args):
    if args.dataset == "abide":
        return ABIDEDataset(
            sourcedir=args.sourcedir,
            roi=args.roi,
            k_fold=5,
            label_column=args.label_column,
            nifti_dir=args.nifti_dir,
            label_csv=args.label_csv,
            subject_column=args.subject_column
        )
    elif args.dataset == "adni":
        return ADNIDataset(
            sourcedir=args.sourcedir,
            roi=args.roi,
            k_fold=5,
            label_column=args.label_column,
            nifti_dir=args.nifti_dir,
            label_csv=args.label_csv,
            subject_column=args.subject_column
        )
    elif args.dataset == "ppmi":
        return PPMIDataset(
            sourcedir=args.sourcedir,
            roi=args.roi,
            k_fold=5,
            label_column=args.label_column,
            nifti_dir=args.nifti_dir,
            label_csv=args.label_csv,
            subject_column=args.subject_column
        )
    else:
        return HCPDataset(
            sourcedir=args.sourcedir,
            roi=args.roi,
            k_fold=5,
            nifti_dir=args.nifti_dir,
            label_csv=args.label_csv,
            label_column=args.label_column,
            subject_column=args.subject_column,
            recursive=args.recursive_nifti,
            nifti_glob=args.nifti_glob,
        )


# =========================================================
# Main
# =========================================================
def main():
    p = argparse.ArgumentParser()

    # dataset
    p.add_argument("--dataset", type=str, choices=["abide", "adni", "ppmi", "hcp"], default="abide")
    p.add_argument("--sourcedir", type=str, required=True)
    p.add_argument("--nifti-dir", type=str, default="img")
    p.add_argument("--label-csv", type=str, default="labels.csv")
    p.add_argument("--label-column", type=str, default="DX_GROUP")
    p.add_argument("--subject-column", type=str, default="subject_id")
    p.add_argument("--recursive-nifti", action="store_true", default=False,
                   help="Recursively scan NIfTI files under nifti-dir; useful for HCP pretraining.")
    p.add_argument("--nifti-glob", type=str, default="*.nii*",
                   help="Glob used by HCP NIfTI scanning, e.g. '*rfMRI_REST*.nii.gz'.")
    p.add_argument("--roi", type=str, choices=["schaefer", "aal", "destrieux", "harvard_oxford"], default="schaefer")

    # segmentation
    p.add_argument("--segmentation-mode", type=str, choices=["hmm", "cap_cluster"], default="hmm")
    p.add_argument("--n-states", type=int, default=6)
    p.add_argument("--min-gap", type=int, default=3)
    p.add_argument("--cap-z", type=float, default=1.5)
    p.add_argument("--max-segments", type=int, default=0,
                   help="Maximum segments; 0 keeps the complete state sequence.")

    # graph sparsify
    p.add_argument("--topk", type=int, default=10)

    p.add_argument("--conn-mode", type=str, choices=["pearson", "ledoit_wolf"], default="pearson")

    p.add_argument("--feat-mode", type=str, choices=["mean", "mean_std", "mean_std_topkconn", "conn_profile", "mean_std_groupconn", "hmm_state_netfc"], default="mean_std")

    # cache
    p.add_argument("--graph-cache-dir", type=str, required=True, help="Final cache directory (full path).")
    p.add_argument("--num-subjects", type=int, default=-1)
    p.add_argument("--overwrite", action="store_true")

    args = p.parse_args()

    base = get_base_dataset(args)
    network_ids = None
    num_networks = None
    if args.roi == "schaefer" and hasattr(base, "roi_centroids"):
        df = base.roi_centroids
        if "ROI Name" in df.columns:
            names = df["ROI Name"].tolist()
            network_names = []
            for name in names:
                parts = str(name).split("_")
                if len(parts) >= 3:
                    network_names.append(parts[2])
                else:
                    network_names.append("Unknown")
            unique_names = sorted(set(network_names))
            name_to_id = {n: i for i, n in enumerate(unique_names)}
            ids = [name_to_id[n] for n in network_names]
            network_ids = torch.tensor(ids, dtype=torch.long)
            num_networks = len(unique_names)
    out_dir = Path(args.graph_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(base)
    limit = total if args.num_subjects in (-1, None) else min(args.num_subjects, total)

    print(f"\n📦 Cache directory: {out_dir}")
    print(f"📌 Total subjects: {total}, Processing: {limit}")
    print(f"🔁 overwrite: {args.overwrite}")
    print(f"🧠 feat_mode: {args.feat_mode}\n")

    saved, skipped = 0, 0

    for i in range(limit):
        sample = base[i]
        sid = sample.get("subject_id", f"sub_{i:05d}")
        ts = sample["timeseries"]

        label_raw = sample["label"]
        label = int(label_raw.item()) if torch.is_tensor(label_raw) else int(label_raw)
        site = sample.get("site", None)
        site_index_raw = sample.get("site_index", None)
        if isinstance(site_index_raw, torch.Tensor):
            site_index = int(site_index_raw.item())
        elif site_index_raw is None:
            site_index = -1
        else:
            site_index = int(site_index_raw)

        path = out_dir / f"{sid}.pt"
        if path.exists() and not args.overwrite:
            skipped += 1
            continue

        graphs = build_graphs(
            timeseries=ts,
            mode=args.segmentation_mode,
            n_states=args.n_states,
            min_gap=args.min_gap,
            cap_z=args.cap_z,
            max_segments=args.max_segments,
            topk=args.topk,
            feat_mode=args.feat_mode,
            min_len_hmm=3,
            min_len_cap=2,
            network_ids=network_ids,
            num_networks=num_networks,
            conn_mode=args.conn_mode
        )

        payload = {
            "subject_id": sid,
            "label": label,
            "site": site,
            "site_index": site_index,
            **graphs,

            "segmentation_mode": args.segmentation_mode,
            "n_states": args.n_states,
            "min_gap": args.min_gap,
            "max_segments": args.max_segments,
            "topk": args.topk,
            "feat_mode": args.feat_mode
        }

        torch.save(payload, str(path))
        saved += 1

        if saved % 50 == 0:
            print(f"[{saved}/{limit}] cached -> {out_dir}")

    print(f"\n✅ Done! Saved {saved} files to: {out_dir}")
    print(f"⏭️  Skipped {skipped} existing files (use --overwrite to rebuild)\n")


if __name__ == "__main__":
    main()
