import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from precompute_graph_cache import build_graphs, compute_corr, topk_sparsify_adj


def inspect_1d(path: str):
    data = np.loadtxt(path)
    print("shape:", data.shape)
    print("前5行前5列:\n", data[:5, :5])

    col_var = data.std(axis=0)
    print("列数:", data.shape[1])
    print("每列标准差的最小/最大值:", col_var.min(), col_var.max())
    print("标准差≈0的列数:", (col_var < 1e-6).sum())
    return data


def build_dynamic_graph_from_1d(
    data: np.ndarray,
    mode: str = "hmm",
    n_states: int = 8,
    min_gap: int = 3,
    max_segments: int = 10,
    topk: int = 20,
    feat_mode: str = "hmm_state_netfc",
    conn_mode: str = "pearson",
    window_size: int = 40,
    window_step: int = 5,
):
    ts = torch.from_numpy(data).float()
    if mode == "window":
        T, N = ts.shape
        events = []
        node_embeddings = []
        adj_matrices = []
        edge_weights = []
        start = 0
        while start + window_size <= T and len(events) < max_segments:
            end = start + window_size
            seg = ts[start:end]
            mean_feat = seg.mean(dim=0, keepdim=True)
            std_feat = seg.std(dim=0, unbiased=False, keepdim=True)
            feats = torch.cat([mean_feat, std_feat], dim=0).t()
            node_embeddings.append(feats)
            corr = compute_corr(seg, conn_mode=conn_mode)
            edge_index, edge_weight = topk_sparsify_adj(corr, topk=topk, add_self_loop=True)
            adj_matrices.append([edge_index])
            edge_weights.append([edge_weight])
            events.append((start, end - 1))
            start += window_step
        timestamp = len(events)
        feat_dim = node_embeddings[0].shape[1] if node_embeddings else 0
        result = {
            "node_embeddings": node_embeddings,
            "adj_matrices": adj_matrices,
            "edge_weights": edge_weights,
            "events": events,
            "durations": [int(e - s + 1) for s, e in events],
            "event_labels": None,
            "state_sequence": None,
            "state_transition_matrix": None,
            "timestamp": timestamp,
            "feat_dim": feat_dim,
        }
    else:
        result = build_graphs(
            timeseries=ts,
            mode=mode,
            n_states=n_states,
            min_gap=min_gap,
            cap_z=1.5,
            max_segments=max_segments,
            topk=topk,
            feat_mode=feat_mode,
            min_len_hmm=3,
            min_len_cap=2,
            conn_mode=conn_mode,
        )

    node_embeddings = result["node_embeddings"]
    adj_matrices = result["adj_matrices"]
    events = result["events"]
    timestamp = result["timestamp"]
    feat_dim = result["feat_dim"]

    print("分段数(timestamp):", timestamp)
    print("事件区间(events)前几段:", events[:5])
    if node_embeddings:
        print("单段节点特征形状:", node_embeddings[0].shape)
    if adj_matrices:
        first_edge_index = adj_matrices[0][0]
        print("第一段边数量:", first_edge_index.shape[1])
    print("feat_dim:", feat_dim)

    return result


def _build_label_and_site_mapping(df: pd.DataFrame, label_column: str, site_column: str | None):
    uniq_labels = sorted(pd.unique(df[label_column]))
    if uniq_labels == [0, 1]:
        label_mapping = {0: 0, 1: 1}
    elif uniq_labels == [1, 2]:
        label_mapping = {1: 0, 2: 1}
    else:
        label_mapping = {lbl: i for i, lbl in enumerate(uniq_labels)}

    site_mapping = None
    if site_column is not None and site_column in df.columns:
        uniq_sites = sorted(pd.unique(df[site_column]))
        site_mapping = {s: i for i, s in enumerate(uniq_sites)}

    return label_mapping, site_mapping


def _compute_window_corr_sequence(
    ts: torch.Tensor,
    window_size: int,
    window_step: int,
    conn_mode: str,
):
    T = ts.shape[0]
    if T < window_size:
        return None
    corr_list: list[torch.Tensor] = []
    start = 0
    while start + window_size <= T:
        end = start + window_size
        seg = ts[start:end]
        corr = compute_corr(seg, conn_mode=conn_mode)
        corr_list.append(corr)
        start += window_step
    if not corr_list:
        return None
    return torch.stack(corr_list, dim=0)


def _ema_smooth_corr_sequence(corr_seq: torch.Tensor, ema_lambda: float):
    if ema_lambda <= 0.0:
        return corr_seq
    if ema_lambda >= 1.0:
        return corr_seq
    T = corr_seq.shape[0]
    out = []
    prev = corr_seq[0]
    out.append(prev)
    for t in range(1, T):
        prev = ema_lambda * prev + (1.0 - ema_lambda) * corr_seq[t]
        out.append(prev)
    return torch.stack(out, dim=0)


def _topk_sparsify_dense_sequence(corr_seq: torch.Tensor, topk: int):
    if topk is None or topk <= 0:
        return corr_seq
    T, N, _ = corr_seq.shape
    out = torch.zeros_like(corr_seq)
    for t in range(T):
        m = corr_seq[t]
        abs_m = m.abs()
        k = min(topk, N)
        _, inds = torch.topk(abs_m, k=k, dim=1)
        mask = torch.zeros_like(m)
        mask.scatter_(1, inds, 1.0)
        out[t] = m * mask
    return out


def _flatten_upper_tri_sequence(corr_seq: torch.Tensor):
    T, N, _ = corr_seq.shape
    idx = torch.triu_indices(N, N, offset=1)
    edges = corr_seq[:, idx[0], idx[1]]
    mean = edges.mean(dim=0)
    std = edges.std(dim=0)
    feat = torch.cat([mean, std], dim=0)
    return feat


def compute_dfc_features_from_1d(
    data: np.ndarray,
    window_size: int = 40,
    window_step: int = 5,
    conn_mode: str = "ledoit_wolf",
    ema_lambda: float = 0.8,
    topk: int = 20,
):
    ts = torch.from_numpy(data).float()
    corr_seq = _compute_window_corr_sequence(
        ts=ts,
        window_size=window_size,
        window_step=window_step,
        conn_mode=conn_mode,
    )
    if corr_seq is None:
        return None
    corr_seq = _ema_smooth_corr_sequence(corr_seq, ema_lambda=ema_lambda)
    corr_seq = _topk_sparsify_dense_sequence(corr_seq, topk=topk)
    feat = _flatten_upper_tri_sequence(corr_seq)
    return feat.cpu().numpy()


def build_cache_from_1d_dir(
    input_dir: str,
    graph_cache_dir: str,
    label_csv: str,
    subject_column: str = "subject_id",
    label_column: str = "DX_GROUP",
    site_column: str | None = None,
    file_suffix: str = ".1D",
    mode: str = "hmm",
    n_states: int = 8,
    min_gap: int = 3,
    max_segments: int = 10,
    topk: int = 20,
    feat_mode: str = "hmm_state_netfc",
    conn_mode: str = "pearson",
    window_size: int = 40,
    window_step: int = 5,
):
    input_root = Path(input_dir)
    if not input_root.exists():
        raise FileNotFoundError(f"输入 1D 目录不存在: {input_root}")

    out_dir = Path(graph_cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(label_csv)
    if subject_column not in df.columns or label_column not in df.columns:
        raise ValueError(f"label_csv 必须包含列: {subject_column}, {label_column}")

    label_mapping, site_mapping = _build_label_and_site_mapping(df, label_column, site_column)

    subjects = df[subject_column].astype(str).tolist()
    saved = 0
    skipped = 0

    sid_to_cand = {}
    min_length = None

    for sid in subjects:
        sid_str = str(sid)
        subject_dir = input_root / sid_str

        cand = None
        if subject_dir.exists() and subject_dir.is_dir():
            for f in subject_dir.iterdir():
                if f.is_file() and f.name.endswith(file_suffix):
                    cand = f
                    break
        else:
            direct = input_root / f"{sid_str}{file_suffix}"
            if direct.exists() and direct.is_file():
                cand = direct

        if cand is None:
            print(f"跳过 {sid_str}: 未找到后缀为 {file_suffix} 的 1D 文件")
            continue

        try:
            data = np.loadtxt(str(cand))
        except Exception as e:
            print(f"跳过 {sid_str}: 读取 1D 文件失败: {e}")
            continue

        if data.ndim == 1:
            length = data.shape[0]
        else:
            length = data.shape[0]

        if min_length is None or length < min_length:
            min_length = int(length)

        sid_to_cand[sid_str] = cand

    if min_length is None:
        print("没有找到任何有效的 1D 文件用于生成缓存")
        return

    print(f"统一时间长度(截断): {min_length}")

    for sid in subjects:
        sid_str = str(sid)
        cand = sid_to_cand.get(sid_str, None)
        if cand is None:
            continue

        out_path = out_dir / f"{sid_str}.pt"
        if out_path.exists():
            skipped += 1
            continue

        data = np.loadtxt(str(cand))
        if data.shape[0] > min_length:
            data = data[:min_length]

        graphs = build_dynamic_graph_from_1d(
            data,
            mode=mode,
            n_states=n_states,
            min_gap=min_gap,
            max_segments=max_segments,
            topk=topk,
            feat_mode=feat_mode,
            conn_mode=conn_mode,
            window_size=window_size,
            window_step=window_step,
        )

        row = df[df[subject_column].astype(str) == sid_str]
        if row.empty:
            print(f"跳过 {sid_str}: 在 {label_csv} 中未找到标签")
            continue
        raw_label = row.iloc[0][label_column]
        try:
            raw_i = int(raw_label)
        except Exception:
            raw_i = raw_label
        label_val = int(label_mapping.get(raw_i, 0))

        site_index = -1
        if site_column is not None and site_column in df.columns and site_mapping is not None:
            raw_site = row.iloc[0][site_column]
            site_index = int(site_mapping.get(raw_site, -1))

        payload = {
            "subject_id": sid_str,
            "label": torch.tensor(label_val, dtype=torch.long),
            "site_index": torch.tensor(site_index, dtype=torch.long),
            "node_embeddings": graphs["node_embeddings"],
            "adj_matrices": graphs["adj_matrices"],
            "edge_weights": graphs["edge_weights"],
            "timestamp": graphs["timestamp"],
            "events": graphs["events"],
            "durations": graphs.get("durations"),
            "event_labels": graphs.get("event_labels"),
            "state_sequence": graphs.get("state_sequence"),
            "state_transition_matrix": graphs.get("state_transition_matrix"),
            "feat_dim": graphs["feat_dim"],
            "segmentation_mode": mode,
            "n_states": n_states,
            "min_gap": min_gap,
            "max_segments": max_segments,
            "topk": topk,
            "feat_mode": feat_mode,
        }

        torch.save(payload, str(out_path))
        saved += 1

        if saved % 50 == 0:
            print(f"[{saved}] cached -> {out_dir}")

    print(f"\n完成缓存生成: 新保存 {saved} 个，被跳过 {skipped} 个已存在样本")


def run_dfc_baseline_from_1d_dir(
    input_dir: str,
    label_csv: str,
    subject_column: str = "subject_id",
    label_column: str = "DX_GROUP",
    site_column: str | None = None,
    file_suffix: str = ".1D",
    window_size: int = 40,
    window_step: int = 5,
    conn_mode: str = "ledoit_wolf",
    ema_lambda: float = 0.8,
    topk: int = 20,
    n_splits: int = 5,
):
    input_root = Path(input_dir)
    if not input_root.exists():
        raise FileNotFoundError(f"输入 1D 目录不存在: {input_root}")

    df = pd.read_csv(label_csv)
    if subject_column not in df.columns or label_column not in df.columns:
        raise ValueError(f"label_csv 必须包含列: {subject_column}, {label_column}")

    label_mapping, site_mapping = _build_label_and_site_mapping(df, label_column, site_column)

    subjects = df[subject_column].astype(str).tolist()
    features = []
    labels = []
    groups = []
    used_subjects = 0
    skipped_short = 0
    skipped_missing = 0

    for sid in subjects:
        sid_str = str(sid)
        subject_dir = input_root / sid_str

        cand = None
        if subject_dir.exists() and subject_dir.is_dir():
            for f in subject_dir.iterdir():
                if f.is_file() and f.name.endswith(file_suffix):
                    cand = f
                    break
        else:
            direct = input_root / f"{sid_str}{file_suffix}"
            if direct.exists() and direct.is_file():
                cand = direct

        if cand is None:
            skipped_missing += 1
            continue

        data = np.loadtxt(str(cand))
        feat = compute_dfc_features_from_1d(
            data=data,
            window_size=window_size,
            window_step=window_step,
            conn_mode=conn_mode,
            ema_lambda=ema_lambda,
            topk=topk,
        )
        if feat is None:
            skipped_short += 1
            continue

        row = df[df[subject_column].astype(str) == sid_str]
        if row.empty:
            continue
        raw_label = row.iloc[0][label_column]
        try:
            raw_i = int(raw_label)
        except Exception:
            raw_i = raw_label
        label_val = int(label_mapping.get(raw_i, 0))

        site_index = -1
        if site_column is not None and site_column in df.columns and site_mapping is not None:
            raw_site = row.iloc[0][site_column]
            site_index = int(site_mapping.get(raw_site, -1))

        features.append(feat)
        labels.append(label_val)
        groups.append(site_index)
        used_subjects += 1

    if used_subjects == 0:
        raise RuntimeError("没有有效的被试用于 dFC baseline 评估")

    X = np.stack(features, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64)

    print(f"用于 dFC baseline 的被试数: {used_subjects}")
    print(f"跳过(无 1D 文件): {skipped_missing}, 跳过(时序太短): {skipped_short}")
    print(f"特征矩阵形状: {X.shape}")

    gkf = GroupKFold(n_splits=n_splits)
    bal_acc_list = []
    auc_list = []

    fold = 1
    for train_idx, test_idx in gkf.split(X, y, g):
        X_train = X[train_idx]
        X_test = X[test_idx]
        y_train = y[train_idx]
        y_test = y[test_idx]

        scaler = StandardScaler()
        X_train_std = scaler.fit_transform(X_train)
        X_test_std = scaler.transform(X_test)

        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_std, y_train)

        y_pred = clf.predict(X_test_std)
        if len(np.unique(y_test)) > 1:
            y_prob = clf.predict_proba(X_test_std)[:, 1]
            auc = roc_auc_score(y_test, y_prob)
        else:
            auc = float("nan")

        bal_acc = balanced_accuracy_score(y_test, y_pred)
        bal_acc_list.append(bal_acc)
        auc_list.append(auc)

        print(f"Fold {fold}: balanced_acc={bal_acc:.4f}, auc={auc:.4f}")
        fold += 1

    mean_bal_acc = float(np.nanmean(bal_acc_list))
    std_bal_acc = float(np.nanstd(bal_acc_list))
    mean_auc = float(np.nanmean(auc_list))
    std_auc = float(np.nanstd(auc_list))

    print("\n===== dFC baseline (滑窗 Ledoit-Wolf+top-k+EMA) 结果 =====")
    print(f"Balanced accuracy: {mean_bal_acc:.4f} ± {std_bal_acc:.4f}")
    print(f"AUC: {mean_auc:.4f} ± {std_auc:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inspect-1d", type=str, default=None)
    parser.add_argument("--batch-dir", type=str, default=None)
    parser.add_argument("--graph-cache-dir", type=str, default=None)
    parser.add_argument("--label-csv", type=str, default=None)
    parser.add_argument("--subject-column", type=str, default="subject_id")
    parser.add_argument("--label-column", type=str, default="DX_GROUP")
    parser.add_argument("--site-column", type=str, default=None)
    parser.add_argument("--file-suffix", type=str, default=".1D")
    parser.add_argument("--n-states", type=int, default=8)
    parser.add_argument("--min-gap", type=int, default=3)
    parser.add_argument("--max-segments", type=int, default=10)
    parser.add_argument("--topk", type=int, default=20)
    parser.add_argument("--feat-mode", type=str, default="hmm_state_netfc")
    parser.add_argument("--segmentation-mode", type=str, choices=["hmm", "window"], default="hmm")
    parser.add_argument("--conn-mode", type=str, choices=["pearson", "ledoit_wolf"], default="pearson")
    parser.add_argument("--dfc-baseline", action="store_true")
    parser.add_argument("--window-size", type=int, default=40)
    parser.add_argument("--window-step", type=int, default=5)
    parser.add_argument("--ema-lambda", type=float, default=0.8)
    parser.add_argument("--dfc-splits", type=int, default=5)
    args = parser.parse_args()

    if args.inspect_1d is not None:
        p = Path(args.inspect_1d)
        if not p.exists():
            raise FileNotFoundError(f"1D 文件不存在: {p}")
        data = inspect_1d(str(p))
        build_dynamic_graph_from_1d(
            data,
            mode=args.segmentation_mode,
            n_states=args.n_states,
            min_gap=args.min_gap,
            max_segments=args.max_segments,
            topk=args.topk,
            feat_mode=args.feat_mode,
            conn_mode=args.conn_mode,
            window_size=args.window_size,
            window_step=args.window_step,
        )
        return

    if args.batch_dir is not None and args.dfc_baseline:
        if args.label_csv is None:
            raise ValueError("dFC baseline 模式需要指定 --label-csv")
        run_dfc_baseline_from_1d_dir(
            input_dir=args.batch_dir,
            label_csv=args.label_csv,
            subject_column=args.subject_column,
            label_column=args.label_column,
            site_column=args.site_column,
            file_suffix=args.file_suffix,
            window_size=args.window_size,
            window_step=args.window_step,
            conn_mode=args.conn_mode,
            ema_lambda=args.ema_lambda,
            topk=args.topk,
            n_splits=args.dfc_splits,
        )
        return

    if args.batch_dir is not None:
        if args.graph_cache_dir is None or args.label_csv is None:
            raise ValueError("批量模式需要同时指定 --graph-cache-dir 和 --label-csv")
        build_cache_from_1d_dir(
            input_dir=args.batch_dir,
            graph_cache_dir=args.graph_cache_dir,
            label_csv=args.label_csv,
            subject_column=args.subject_column,
            label_column=args.label_column,
            site_column=args.site_column,
            file_suffix=args.file_suffix,
            mode=args.segmentation_mode,
            n_states=args.n_states,
            min_gap=args.min_gap,
            max_segments=args.max_segments,
            topk=args.topk,
            feat_mode=args.feat_mode,
            conn_mode=args.conn_mode,
            window_size=args.window_size,
            window_step=args.window_step,
        )
        return

    parser.print_help()


if __name__ == "__main__":
    main()
