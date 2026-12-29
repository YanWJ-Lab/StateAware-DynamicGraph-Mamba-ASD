import torch
import numpy as np
from random import randrange
import torch.nn.functional as F
from sklearn.cluster import KMeans


# Re-introduce hmmlearn for full-sequence HMM segmentation
try:
    # Numerical-only, gated log-count underflow fix; all GHMM parameters remain unchanged.
    from utils.ghmm_logsafe import LogSafeGaussianHMM as GaussianHMM
    _HMM_AVAILABLE = True
except Exception:
    _HMM_AVAILABLE = False

def corrcoef(x):
    """
    计算相关系数矩阵
    Args:
        x: shape [n_samples, n_features] or [batch, n_samples, n_features]
    Returns:
        相关系数矩阵 [n_features, n_features] or [batch, n_features, n_features]
    """
    # 输入2D和3D可以
    orig_dim = x.dim()
    if orig_dim == 3:
        batch_size, n_samples, n_features = x.size()
        x = x.reshape(-1, n_features)  # Combine batch and samples dimensions
    else:
        n_samples, n_features = x.size()
    
    # Check for constant features
    std = torch.std(x, dim=0, keepdim=True)
    const_mask = std == 0
    if const_mask.any():
        print(f"Warning: Found {const_mask.sum().item()} constant features")
        # Add small noise to constant features to avoid division by zero
        noise = torch.randn_like(x) * 1e-8
        x = torch.where(const_mask, x + noise, x)
    
    # Center the data
    mean_x = x.mean(0, keepdim=True)
    xm = x.sub(mean_x)
    
    # Compute correlation matrix
    c = xm.t().mm(xm)
    c = c / (n_samples - 1)
    
    # Compute standard deviations
    d = torch.diag(c)
    # Add small epsilon to avoid division by zero
    eps = 1e-8
    stddev = torch.pow(d + eps, 0.5)
    
    # Normalize
    c = c.div(stddev.unsqueeze(1))
    c = c.div(stddev.unsqueeze(0))
    
    # Handle numerical instabilities
    c = torch.where(torch.isnan(c), torch.zeros_like(c), c)
    c = torch.clamp(c, -1.0, 1.0)
    
    # Set diagonal to 1.0 (self-correlation)
    c.diagonal().fill_(1.0)
    
    # Reshape back to 3D if input was 3D
    if orig_dim == 3:
        c = c.reshape(batch_size, n_features, n_features)
    
    return c

def get_fc(timeseries, sampling_point, window_size, self_loop=True):
    """
    计算单个被试在单个时间窗内的功能连接矩阵
    Args:
        timeseries: 时间序列数据 [time, node] or [batch, time, node]
        sampling_point: 采样起始点
        window_size: 时间窗大小
        self_loop: 是否保留自环
    Returns:
        功能连接矩阵 [node, node] or [batch, node, node]
    """
    # Extract the time window
    if timeseries.dim() == 3:
        # For batched input
        fc = corrcoef(timeseries[:, sampling_point:sampling_point+window_size, :])
    else:
        # For single sample input
        fc = corrcoef(timeseries[sampling_point:sampling_point+window_size, :].unsqueeze(0)).squeeze(0)
    
    if not self_loop:
        # Remove self-loops by subtracting identity matrix
        if fc.dim() == 3:
            fc = fc - torch.eye(fc.size(-1)).unsqueeze(0).to(fc.device)
        else:
            fc = fc - torch.eye(fc.size(0)).to(fc.device)
    
    return fc

def process_dynamic_fc(minibatch_timeseries, window_size, window_stride, dynamic_length=None, sampling_init=None, self_loop=True):
    """
    处理动态功能连接
    Args:
        minibatch_timeseries: 输入时间序列 [minibatch x time x node]
        window_size: 时间窗大小
        window_stride: 时间窗滑动步长
        dynamic_length: 动态长度
        sampling_init: 采样起始点
        self_loop: 是否保留自环
    Returns:
        dynamic_fc: 动态功能连接矩阵 [minibatch x time x node x node]
        sampling_points: 采样点列表
    """
    if dynamic_length is None:
        dynamic_length = minibatch_timeseries.shape[1]
        sampling_init = 0
    else:
        if isinstance(sampling_init, int):
            assert minibatch_timeseries.shape[1] > sampling_init + dynamic_length
    assert sampling_init is None or isinstance(sampling_init, int)
    assert minibatch_timeseries.ndim == 3
    assert dynamic_length > window_size

    if sampling_init is None:
        sampling_init = randrange(minibatch_timeseries.shape[1]-dynamic_length+1)
    sampling_points = list(range(sampling_init, sampling_init+dynamic_length-window_size, window_stride))

    minibatch_fc_list = [get_fc(minibatch_timeseries, sampling_point, window_size, self_loop) for sampling_point in sampling_points]
    dynamic_fc = torch.stack(minibatch_fc_list, dim=1)

    return dynamic_fc, sampling_points


def check_fmri_preprocessing_quality(timeseries: torch.Tensor, 
                                  task_design=None, 
                                  verbose: bool = True) -> dict:
    """
    检查fMRI预处理质量，确保适合CAP分析
    
    Args:
        timeseries: [T, N] 时间序列数据
        task_design: 任务设计矩阵（可选）
        verbose: 是否打印详细信息
        
    Returns:
        dict: 质量检查结果
    """
    results = {}
    
    # 1. 基本数据质量检查
    T, N = timeseries.shape
    results['shape'] = (T, N)
    
    # 检查NaN和无穷大值
    nan_count = torch.isnan(timeseries).sum().item()
    inf_count = torch.isinf(timeseries).sum().item()
    results['nan_count'] = nan_count
    results['inf_count'] = inf_count
    
    if verbose and (nan_count > 0 or inf_count > 0):
        print(f"⚠️ Warning: Found {nan_count} NaN values, {inf_count} infinite values")
    
    # 2. 时间序列质量检查
    # 检查常数ROI
    std_per_roi = timeseries.std(dim=0)
    constant_rois = (std_per_roi < 1e-6).sum().item()
    results['constant_rois'] = constant_rois
    
    if verbose and constant_rois > 0:
        print(f"⚠️ Warning: {constant_rois} ROIs have constant values")
    
    # 3. CAP特定检查
    # 计算全脑幅度
    amp = timeseries.pow(2).sum(dim=1).sqrt()
    amp_mean = amp.mean().item()
    amp_std = amp.std().item()
    amp_cv = amp_std / amp_mean if amp_mean > 0 else 0
    
    results['amplitude_stats'] = {
        'mean': amp_mean,
        'std': amp_std,
        'cv': amp_cv
    }
    
    if verbose:
        print(f"Brain amplitude - Mean: {amp_mean:.3f}, Std: {amp_std:.3f}, CV: {amp_cv:.3f}")
    
    # 4. 时间序列长度检查
    if T < 100:
        results['length_warning'] = "Short timeseries may not provide reliable CAP events"
        if verbose:
            print(f"⚠️ Warning: {results['length_warning']}")
    
    # 5. ROI数量检查
    if N < 20:
        results['roi_warning'] = "Few ROIs may not provide meaningful CAP patterns"
        if verbose:
            print(f"⚠️ Warning: {results['roi_warning']}")
    
    # 6. 信号质量评估
    # 计算信噪比（简化版）
    signal_power = amp.pow(2).mean().item()
    noise_estimate = timeseries.std().item()  # 简化噪声估计
    snr = signal_power / (noise_estimate ** 2) if noise_estimate > 0 else 0
    results['snr'] = snr
    
    if verbose:
        print(f"Estimated SNR: {snr:.3f}")
    
    # 7. 任务设计对齐检查
    if task_design is not None:
        if hasattr(task_design, 'shape'):
            task_len = task_design.shape[0]
        else:
            task_len = len(task_design)
        
        if task_len != T:
            results['alignment_warning'] = f"Task design length ({task_len}) != Timeseries length ({T})"
            if verbose:
                print(f"⚠️ Warning: {results['alignment_warning']}")
    

    
    return results

def detect_hmm_segmentation(
    timeseries: torch.Tensor,
    n_states: int = 5,
    min_gap: int = 0,
    min_len: int = 5,
    return_state_sequence: bool = False,
):
    """Full-sequence segmentation using GaussianHMM (hmmlearn).

    Args:
        timeseries: [T, N] float tensor
        n_states: number of HMM hidden states
        min_gap: if consecutive runs of the same state are separated by <= min_gap, merge
        min_len: merge shorter events into a neighbor to avoid overlapping segments

    Returns:
        events: list of (start, end) inclusive
        event_labels: list of state ids aligned with events
        state_sequence: optional Viterbi state id for each time point
    """
    assert timeseries.ndim == 2, "timeseries should be [T, N]"
    if not _HMM_AVAILABLE:
        raise ImportError("hmmlearn is required for HMM segmentation. Please install 'hmmlearn'.")

    T, N = timeseries.shape
    X = timeseries.detach().cpu().numpy()
    # Standardize per ROI for stable HMM fitting
    X_std = (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-12)

    # Ensure n_states is reasonable
    n_states = max(1, min(int(n_states), max(1, T)))

    # Fit Gaussian HMM with diagonal covariance (more stable, fewer params)
    hmm = GaussianHMM(
        n_components=n_states,
        covariance_type='diag',
        n_iter=200,
        random_state=0,
        verbose=False,
    )
    with np.errstate(all='ignore'):
        hmm.fit(X_std)
        _, labels = hmm.decode(X_std, algorithm="viterbi")
        labels = labels.astype(np.int32)

    events: list[tuple[int, int]] = []
    event_labels: list[int] = []
    if T == 0:
        if return_state_sequence:
            return events, event_labels, []
        return events, event_labels

    runs = []
    s = 0
    cur = int(labels[0])
    for t in range(1, T):
        lab = int(labels[t])
        if lab != cur:
            runs.append([s, t - 1, cur])
            s = t
            cur = lab
    runs.append([s, T - 1, cur])

    def coalesce_adjacent(items):
        if not items:
            return items
        merged = [items[0]]
        for s_i, e_i, lab_i in items[1:]:
            last = merged[-1]
            if last[2] == lab_i and last[1] + 1 >= s_i:
                last[1] = max(last[1], e_i)
            else:
                merged.append([s_i, e_i, lab_i])
        return merged

    if min_gap > 0 and len(runs) >= 3:
        changed = True
        while changed:
            changed = False
            new_runs = []
            i = 0
            while i < len(runs):
                if (
                    i + 2 < len(runs)
                    and runs[i][2] == runs[i + 2][2]
                    and (runs[i + 1][1] - runs[i + 1][0] + 1) <= min_gap
                ):
                    new_runs.append([runs[i][0], runs[i + 2][1], runs[i][2]])
                    i += 3
                    changed = True
                else:
                    new_runs.append(runs[i])
                    i += 1
            runs = coalesce_adjacent(new_runs)

    min_len = max(1, int(min_len))
    i = 0
    while len(runs) > 1 and i < len(runs):
        s_i, e_i, lab_i = runs[i]
        if e_i - s_i + 1 >= min_len:
            i += 1
            continue

        if i == 0:
            runs[1][0] = s_i
            del runs[0]
        elif i == len(runs) - 1:
            runs[i - 1][1] = e_i
            del runs[i]
            i = max(0, i - 1)
        else:
            prev_len = runs[i - 1][1] - runs[i - 1][0] + 1
            next_len = runs[i + 1][1] - runs[i + 1][0] + 1
            if prev_len >= next_len:
                runs[i - 1][1] = e_i
                del runs[i]
                i = max(0, i - 1)
            else:
                runs[i + 1][0] = s_i
                del runs[i]
        runs = coalesce_adjacent(runs)

    events = [(int(s_i), int(e_i)) for s_i, e_i, _ in runs]
    event_labels = [int(lab_i) for _, _, lab_i in runs]

    if return_state_sequence:
        return events, event_labels, labels.tolist()
    return events, event_labels

def detect_cap_events_cluster(
    timeseries: torch.Tensor,
    cap_z: float = 1.5,
    k_clusters: int = 6,
    min_gap: int = 3,
    min_len: int = 2
):
    """
    聚类型CAP：
    1) 用幅度z分数筛选高激活帧
    2) 对这些帧的全脑向量做KMeans聚类
    3) 按簇在时间轴上形成连续片段作为事件

    Args:
        timeseries: [T, N]
        cap_z: 高激活筛选阈值
        k_clusters: 聚类数
        min_gap: 合并连续帧为事件的最小间隔阈
        min_len: 事件的最小长度
    Returns:
        events: [(start, end)] 列表（包含端点）
    """
    assert timeseries.ndim == 2, "timeseries should be [T, N]"
    T, N = timeseries.shape
    # 选高激活帧
    amp = timeseries.pow(2).sum(dim=1).sqrt()  # [T]
    z = (amp - amp.mean()) / amp.std().clamp_min(1e-6)
    idx = torch.nonzero(z > cap_z).squeeze(1).cpu().numpy()
    if idx.size == 0:
        return []
    X = timeseries[idx].cpu().numpy()  # [M, N]

    # 直接使用 EventSegment：在高激活帧序列上拟合EventSegment并解码状态序列
    n_components = max(1, min(k_clusters, X.shape[0]))
    try:
        from eventseg import EventSegment
    except ImportError:
        raise ImportError("eventseg is required for EventSegment-based CAP. Please install 'eventseg'.")
    
    # EventSegment expects [N, T] format (voxels x time)
    X_transposed = X.T  # Convert from [M, N] to [N, M]
    
    # Initialize EventSegment
    event_segment = EventSegment(
        n_events=n_components,
        n_iter=500,
        split_merge=True,
        split_merge_proposals=1
    )
    
    # Fit EventSegment (expects list of datasets)
    event_segment.fit([X_transposed])
    
    # Get segmentation probabilities and convert to hard labels
    seg_prob = event_segment.segments_[0]  # [M, n_events]
    labels = np.argmax(seg_prob, axis=1).astype(np.int32)

    # 为每个簇在时间轴上找连续片段，支持min_gap合并
    events = []
    valid_clusters = sorted(set(labels.tolist()))
    for c in valid_clusters:
        t_c = sorted(idx[labels == c].tolist())
        if not t_c:
            continue
        
        # 合并间隔 <= min_gap 的帧
        merged_segments = []
        s = t_c[0]
        e = t_c[0]
        for t in t_c[1:]:
            if t - e <= min_gap:
                e = t  # 扩展当前段
            else:
                # 结束当前段，开始新段
                merged_segments.append((s, e))
                s = e = t
        merged_segments.append((s, e))  # 添加最后一段
        
        # 为每个合并后的段创建事件
        for s, e in merged_segments:
            if e - s + 1 < min_len:
                e = min(s + (min_len - 1), T - 1)
            events.append((s, e))

    # 去重并按起点排序
    events = sorted(set(events), key=lambda x: (x[0], x[1]))
    return events

def detect_cap_events_cluster_with_labels(
    timeseries: torch.Tensor,
    cap_z: float = 1.5,
    k_clusters: int = 6,
    min_gap: int = 3,
    min_len: int = 2
):
    """
    与 detect_cap_events_cluster 类似，但返回 (events, event_labels)。
    用于可视化按簇上色。
    """
    assert timeseries.ndim == 2, "timeseries should be [T, N]"
    T, N = timeseries.shape

    amp = timeseries.pow(2).sum(dim=1).sqrt()
    z = (amp - amp.mean()) / amp.std().clamp_min(1e-6)
    idx = torch.nonzero(z > cap_z).squeeze(1).cpu().numpy()
    if idx.size == 0:
        return [], []
    X = timeseries[idx].cpu().numpy()

    n_components = max(1, min(k_clusters, X.shape[0]))
    try:
        from eventseg import EventSegment
    except ImportError:
        raise ImportError("eventseg is required for EventSegment-based CAP. Please install 'eventseg'.")
    
    # EventSegment expects [N, T] format (voxels x time)
    X_transposed = X.T  # Convert from [M, N] to [N, M]
    
    # Initialize EventSegment
    event_segment = EventSegment(
        n_events=n_components,
        n_iter=500,
        split_merge=True,
        split_merge_proposals=1
    )
    
    # Fit EventSegment (expects list of datasets)
    event_segment.fit([X_transposed])
    
    # Get segmentation probabilities and convert to hard labels
    seg_prob = event_segment.segments_[0]  # [M, n_events]
    labels = np.argmax(seg_prob, axis=1).astype(np.int32)

    events = []
    event_labels = []
    valid_clusters = sorted(set(labels.tolist()))
    for c in valid_clusters:
        t_c = sorted(idx[labels == c].tolist())
        if not t_c:
            continue
        
        # 合并间隔 <= min_gap 的帧
        merged_segments = []
        s = t_c[0]
        e = t_c[0]
        for t in t_c[1:]:
            if t - e <= min_gap:
                e = t  # 扩展当前段
            else:
                # 结束当前段，开始新段
                merged_segments.append((s, e))
                s = e = t
        merged_segments.append((s, e))  # 添加最后一段
        
        # 为每个合并后的段创建事件
        for s, e in merged_segments:
            if e - s + 1 < min_len:
                e = min(s + (min_len - 1), T - 1)
            events.append((s, e))
            event_labels.append(c)

    # Stable sort events by (start, end) and reorder labels accordingly (pure Python to avoid dtype quirks)
    paired = list(zip(events, event_labels))
    paired.sort(key=lambda x: (x[0][0], x[0][1]))
    events = [p[0] for p in paired]
    event_labels = [p[1] for p in paired]
    return events, event_labels

class AdjacencyProcessor:
    """邻接矩阵处理类"""
    def __init__(self, sparsity):
        self.sparsity = sparsity
    
    def percentile(self, tensor, q):
        """
        计算张量的百分位数
        Args:
            tensor: 输入张量
            q: 百分位数 (0-100)
        Returns:
            百分位数值
        """
        k = 1 + round(.01 * float(q) * (tensor.numel() - 1))
        return tensor.view(-1).kthvalue(k).values.item()

    def collate_adjacency(self, a, sparse=True):
        """
        将邻接矩阵转换为COO格式
        Args:
            a: 输入邻接矩阵
            sparse: 是否使用稀疏格式
        Returns:
            稀疏格式的邻接矩阵
        """
        i_list = []  # 2*nzz 存储非零元素的位置
        v_list = []  # nzz 存储非零元素的值

        for sample, _dyn_a in enumerate(a):
            for timepoint, _a in enumerate(_dyn_a):
                thresholded_a = (_a > self.percentile(_a, 100-self.sparsity))
                _i = thresholded_a.nonzero(as_tuple=False)
                _v = torch.ones(len(_i))
                _i += sample * a.shape[1] * a.shape[2] + timepoint * a.shape[2]
                i_list.append(_i)
                v_list.append(_v)
        
        _i = torch.cat(i_list).T.to(a.device)
        _v = torch.cat(v_list).to(a.device)

        return torch.sparse.FloatTensor(_i, _v, (a.shape[0]*a.shape[1]*a.shape[2], a.shape[0]*a.shape[1]*a.shape[3])) 
