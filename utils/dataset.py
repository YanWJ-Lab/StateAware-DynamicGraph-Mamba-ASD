import os
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from nilearn import datasets, maskers, image
from sklearn.model_selection import StratifiedKFold
from random import shuffle
from torch.utils.data import Dataset
from nilearn.maskers import NiftiLabelsMasker
from nilearn.image import load_img
from sklearn.model_selection import KFold
import nibabel as nib
import torch.nn as nn
from pathlib import Path

class ModuleTimestamping(nn.Module):
    """处理节点特征的时间序列"""
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, dropout=0.0):
        super().__init__()
        self.rnn = nn.GRU(input_dim, hidden_dim, num_layers=num_layers, dropout=dropout)
    
    def forward(self, x):
        """
        参数:
            x: 输入序列 [seq_len, batch_size, input_dim]
        返回:
            输出序列 [seq_len, batch_size, hidden_dim]
        """
        output, _ = self.rnn(x)
        return output

class BrainDataset(Dataset):
    """脑功能连接数据集的基类"""
    
    def __init__(self, sourcedir, roi='schaefer', k_fold=5, target_feature=None):
        """
        初始化数据集
        
        参数:
            sourcedir (str): 数据根目录
            roi (str): ROI模板类型 ('schaefer', 'aal', 'destrieux', 'harvard_oxford')
            k_fold (int): 交叉验证折数
            target_feature (str): 目标特征名称
        """
        self.sourcedir = sourcedir
        self.roi = roi
        self.k_fold = k_fold
        self.target_feature = target_feature
        
        self.subject_list = []
        self.fold_indices = None
        self.current_indices = None
        
        # 加载ROI模板
        self._load_roi_template()
    
    def _load_roi_template(self):
        """加载ROI模板"""
        roi_dir = os.path.join(self.sourcedir, 'roi')
        project_roi_dir = Path(__file__).resolve().parents[1] / 'data' / 'roi'
        if not os.path.exists(roi_dir) and project_roi_dir.exists():
            roi_dir = str(project_roi_dir)
        schaefer_subdir = os.path.join(roi_dir, 'schaefer_2018')
        if self.roi == 'schaefer':
            atlas_path = os.path.join(roi_dir, 'Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz')
            if not os.path.exists(atlas_path):
                alt_atlas_path = os.path.join(
                    schaefer_subdir, 'Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz'
                )
                if os.path.exists(alt_atlas_path):
                    atlas_path = alt_atlas_path
                else:
                    atlas = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7, resolution_mm=2)
                    atlas_path = atlas.maps
            
            # 创建masker
            self.masker = maskers.NiftiLabelsMasker(
                labels_img=atlas_path,
                standardize=True,
                memory='nilearn_cache',
                verbose=0
            )
            
            # 加载ROI中心点坐标（如果需要）
            centroid_path = os.path.join(
                roi_dir, 'Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv'
            )
            if not os.path.exists(centroid_path):
                alt_centroid_path = os.path.join(
                    schaefer_subdir, 'Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.Centroid_RAS.csv'
                )
                if os.path.exists(alt_centroid_path):
                    centroid_path = alt_centroid_path
            if os.path.exists(centroid_path):
                self.roi_centroids = pd.read_csv(centroid_path)
        
        elif self.roi == 'aal':
            atlas = datasets.fetch_atlas_aal()
            self.masker = maskers.NiftiLabelsMasker(
                labels_img=atlas.maps,
                standardize=True,
                memory='nilearn_cache',
                verbose=0
            )
        
        elif self.roi == 'harvard_oxford':
            atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
            self.masker = maskers.NiftiLabelsMasker(
                labels_img=atlas.maps,
                standardize=True,
                memory='nilearn_cache',
                verbose=0
            )
        
        else:
            raise ValueError(f"Unsupported ROI type: {self.roi}")
    
    def set_fold(self, fold, train=True):
        """设置当前使用的数据折"""
        if self.fold_indices is None:
            kf = KFold(n_splits=self.k_fold, shuffle=True, random_state=42)
            self.fold_indices = list(kf.split(self.subject_list))
        
        train_idx, val_idx = self.fold_indices[fold]
        self.current_indices = train_idx if train else val_idx
    
    def __len__(self):
        """返回数据集大小"""
        if self.current_indices is not None:
            return len(self.current_indices)
        return len(self.subject_list)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        raise NotImplementedError

class ClinicalROIDataset(BrainDataset):
    """
    通用临床数据集（ABIDE/ADNI/PPMI）：按“之前的方法”
    NIfTI -> ROI时间序列提取 -> 缓存.pt

    目录约定（可通过参数自定义）：
        sourcedir/
          img/                  # nifti_dir
            <subject_id>.nii.gz (或 .nii)
          labels.csv            # 含 subject_id 与 label 列（列名可配置）
          cache/                # 自动生成，用于缓存提取后的 timeseries

    返回：dict(subject_id, timeseries[T,N], label[int])
    """

    def __init__(
        self,
        sourcedir: str,
        roi: str = 'schaefer',
        k_fold: int = 5,
        label_column: str = 'label',
        nifti_dir: str = 'img',
        label_csv: str = 'labels.csv',
        subject_column: str = 'subject_id',
    ):
        super().__init__(sourcedir, roi, k_fold, target_feature=None)
        self.nifti_dir = os.path.join(self.sourcedir, nifti_dir)
        self.cache_dir = os.path.join(self.sourcedir, 'cache')
        os.makedirs(self.cache_dir, exist_ok=True)

        # 标签
        self.label_csv = os.path.join(self.sourcedir, label_csv)
        if not os.path.exists(self.label_csv):
            raise FileNotFoundError(f"Label CSV not found: {self.label_csv}")
        self.labels_df = pd.read_csv(self.label_csv)
        self.labels_df.columns = [str(c).strip().lstrip("\ufeff") for c in self.labels_df.columns]
        self.subject_column = str(subject_column).strip().lstrip("\ufeff")
        label_column = str(label_column).strip().lstrip("\ufeff")
        if self.subject_column not in self.labels_df.columns or label_column not in self.labels_df.columns:
            raise ValueError(f"labels.csv must contain columns: {self.subject_column} and {label_column}")
        self.label_column = label_column
        uniq = sorted(pd.unique(self.labels_df[self.label_column]))
        if uniq == [0, 1]:
            self.label_mapping = {0: 0, 1: 1}
        elif uniq == [1, 2]:
            self.label_mapping = {1: 0, 2: 1}
        else:
            self.label_mapping = {lbl: i for i, lbl in enumerate(uniq)}
        self.site_column = None
        self.site_mapping = None
        for cand in ["SITE_ID", "SITE", "Site", "site", "SITE_NAME", "site_id"]:
            if cand in self.labels_df.columns:
                self.site_column = cand
                break
        if self.site_column is not None:
            uniq_sites = sorted(pd.unique(self.labels_df[self.site_column]))
            self.site_mapping = {s: i for i, s in enumerate(uniq_sites)}

        # 受试者列表：以 labels.csv 为准，且NIfTI存在
        self.subject_list = []
        for sid in self.labels_df[self.subject_column].tolist():
            if self._nifti_path(sid) is not None:
                self.subject_list.append(sid)
        if not self.subject_list:
            print(f"Warning: No subjects found in {self.nifti_dir}")

    def _nifti_path(self, subject_id: str) -> str | None:
        # 支持常见ABIDE命名：<FILE_ID>.nii.gz、<FILE_ID>_func_preproc.nii.gz、<FILE_ID>__func_preproc.nii.gz
        candidates = []
        for ext in ('.nii.gz', '.nii'):
            candidates.append(os.path.join(self.nifti_dir, f'{subject_id}{ext}'))
            candidates.append(os.path.join(self.nifti_dir, f'{subject_id}_func_preproc{ext}'))
            candidates.append(os.path.join(self.nifti_dir, f'{subject_id}__func_preproc{ext}'))
        for p in candidates:
            if os.path.exists(p):
                return p
        try:
            for fname in os.listdir(self.nifti_dir):
                if fname.endswith(('.nii', '.nii.gz')) and fname.startswith(str(subject_id)) and 'func_preproc' in fname:
                    return os.path.join(self.nifti_dir, fname)
        except Exception:
            pass
        return None

    def _cache_file(self, subject_id: str) -> str:
        return os.path.join(self.cache_dir, f'{subject_id}_timeseries.pt')

    def _load_and_process_fmri(self, subject_id: str):
        # 缓存优先
        cache_file = self._cache_file(subject_id)
        if os.path.exists(cache_file):
            try:
                return torch.load(cache_file)
            except Exception as e:
                print(f"Warning: failed to load cached timeseries for {subject_id} from {cache_file}: {e}")
                try:
                    os.remove(cache_file)
                except Exception:
                    pass

        # 原始NIfTI路径
        fmri_path = self._nifti_path(subject_id)
        if fmri_path is None:
            raise FileNotFoundError(f"NIfTI not found for subject {subject_id} in {self.nifti_dir}")

        # 加载并提取ROI时间序列
        fmri_img = nib.load(fmri_path)
        timeseries = self.masker.fit_transform(fmri_img)  # [T, N]
        timeseries = torch.from_numpy(timeseries).float()
        try:
            torch.save(timeseries, cache_file)
        except Exception as e:
            print(f"Warning: failed to cache timeseries for {subject_id} to {cache_file}: {e}")
        return timeseries

    def __len__(self):
        if self.current_indices is not None:
            return len(self.current_indices)
        return len(self.subject_list)

    def __getitem__(self, idx):
        if self.current_indices is not None:
            idx = self.current_indices[idx]
        subject_id = self.subject_list[idx]

        timeseries = self._load_and_process_fmri(subject_id)
        row = self.labels_df[self.labels_df[self.subject_column] == subject_id].iloc[0]
        raw = row[self.label_column]
        try:
            raw_i = int(raw)
        except Exception:
            raw_i = raw
        label_val = int(self.label_mapping.get(raw_i, 0))
        site = None
        site_index = None
        if self.site_column is not None and self.site_mapping is not None:
            site_raw = row[self.site_column]
            site = str(site_raw)
            site_index = int(self.site_mapping.get(site_raw, -1))
        result = {
            'subject_id': subject_id,
            'timeseries': timeseries,
            'label': torch.tensor(label_val, dtype=torch.long)
        }
        if site is not None:
            result['site'] = site
            result['site_index'] = torch.tensor(site_index, dtype=torch.long)
        return result


class ABIDEDataset(ClinicalROIDataset):
    """ABIDE（自闭症）数据集（NIfTI->ROI->cache）默认标签列DX_GROUP"""
    def __init__(self, sourcedir: str, roi: str = 'schaefer', k_fold: int = 5, label_column: str = 'DX_GROUP', **kwargs):
        super().__init__(sourcedir, roi, k_fold, label_column=label_column, **kwargs)


class ADNIDataset(ClinicalROIDataset):
    """ADNI（阿尔兹海默）数据集（NIfTI->ROI->cache）默认标签列DX"""
    def __init__(self, sourcedir: str, roi: str = 'schaefer', k_fold: int = 5, label_column: str = 'DX', **kwargs):
        super().__init__(sourcedir, roi, k_fold, label_column=label_column, **kwargs)


class PPMIDataset(ClinicalROIDataset):
    """PPMI（帕金森）数据集（NIfTI->ROI->cache）默认标签列DX"""
    def __init__(self, sourcedir: str, roi: str = 'schaefer', k_fold: int = 5, label_column: str = 'DX', **kwargs):
        super().__init__(sourcedir, roi, k_fold, label_column=label_column, **kwargs)


class HCPDataset(BrainDataset):
    """
    HCP 预训练数据集：NIfTI -> ROI 时间序列 -> cache。

    预训练通常只需要健康样本的无标签 fMRI，因此 label_csv 可以省略；
    若提供 label_csv，则按其中 subject_column 顺序读取并保留标签。
    """

    def __init__(
        self,
        sourcedir: str,
        roi: str = 'schaefer',
        k_fold: int = 5,
        nifti_dir: str = 'img',
        label_csv: str | None = None,
        subject_column: str = 'subject_id',
        label_column: str = 'label',
        recursive: bool = True,
        nifti_glob: str = '*.nii*',
        **kwargs,
    ):
        super().__init__(sourcedir, roi, k_fold, target_feature=None)
        _ = kwargs

        root = Path(nifti_dir)
        if not root.is_absolute():
            root = Path(self.sourcedir) / nifti_dir
        self.nifti_dir = root
        self.recursive = bool(recursive)
        self.nifti_glob = nifti_glob
        self.cache_dir = Path(self.sourcedir) / 'cache' / 'hcp_roi_timeseries'
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.subject_column = str(subject_column).strip().lstrip("\ufeff")
        self.label_column = str(label_column).strip().lstrip("\ufeff")
        self.labels_df = None
        self.label_mapping = {0: 0}
        self.site_column = None
        self.site_mapping = None

        label_path = None
        if label_csv not in (None, ""):
            label_path = Path(label_csv)
            if not label_path.is_absolute():
                label_path = Path(self.sourcedir) / label_csv
        if label_path is not None and label_path.exists():
            self.labels_df = pd.read_csv(label_path)
            self.labels_df.columns = [str(c).strip().lstrip("\ufeff") for c in self.labels_df.columns]
            if self.subject_column not in self.labels_df.columns:
                raise ValueError(f"HCP label CSV must contain subject column: {self.subject_column}")
            if self.label_column in self.labels_df.columns:
                uniq = sorted(pd.unique(self.labels_df[self.label_column]))
                if uniq == [0, 1]:
                    self.label_mapping = {0: 0, 1: 1}
                elif uniq == [1, 2]:
                    self.label_mapping = {1: 0, 2: 1}
                else:
                    self.label_mapping = {lbl: i for i, lbl in enumerate(uniq)}
            for cand in ["SITE_ID", "SITE", "Site", "site", "SITE_NAME", "site_id"]:
                if cand in self.labels_df.columns:
                    self.site_column = cand
                    break
            if self.site_column is not None:
                uniq_sites = sorted(pd.unique(self.labels_df[self.site_column]))
                self.site_mapping = {s: i for i, s in enumerate(uniq_sites)}

        self.nifti_paths = self._build_nifti_index()
        if self.labels_df is not None:
            self.subject_list = []
            filtered_paths = {}
            for sid in self.labels_df[self.subject_column].astype(str).tolist():
                path = self._find_nifti_for_subject(sid)
                if path is not None:
                    self.subject_list.append(sid)
                    filtered_paths[sid] = path
            self.nifti_paths = filtered_paths
        else:
            self.subject_list = sorted(self.nifti_paths.keys())

        if not self.subject_list:
            print(f"Warning: No HCP NIfTI files found in {self.nifti_dir}")

    @staticmethod
    def _strip_nifti_suffix(path: Path) -> str:
        name = path.name
        if name.endswith('.nii.gz'):
            return name[:-7]
        if name.endswith('.nii'):
            return name[:-4]
        return path.stem

    @staticmethod
    def _safe_cache_name(subject_id: str) -> str:
        safe = str(subject_id).replace(os.sep, "_").replace("/", "_").replace("\\", "_")
        return f"{safe}_timeseries.pt"

    def _iter_nifti_files(self):
        if not self.nifti_dir.exists():
            return []
        iterator = self.nifti_dir.rglob(self.nifti_glob) if self.recursive else self.nifti_dir.glob(self.nifti_glob)
        return sorted(
            p for p in iterator
            if p.is_file() and (p.name.endswith('.nii') or p.name.endswith('.nii.gz'))
        )

    def _build_nifti_index(self):
        paths = {}
        for path in self._iter_nifti_files():
            sid = self._strip_nifti_suffix(path)
            if sid in paths:
                rel = path.relative_to(self.nifti_dir).as_posix()
                if rel.endswith('.nii.gz'):
                    sid = rel[:-7]
                elif rel.endswith('.nii'):
                    sid = rel[:-4]
                else:
                    sid = rel
                sid = sid.replace("/", "_").replace("\\", "_")
            paths[sid] = path
        return paths

    def _find_nifti_for_subject(self, subject_id: str):
        sid = str(subject_id)
        if sid in self.nifti_paths:
            return self.nifti_paths[sid]
        for key, path in self.nifti_paths.items():
            if key == sid or key.startswith(sid) or path.name.startswith(sid):
                return path
        return None

    def _cache_file(self, subject_id: str) -> Path:
        return self.cache_dir / self._safe_cache_name(subject_id)

    def _load_and_process_fmri(self, subject_id: str):
        cache_file = self._cache_file(subject_id)
        if cache_file.exists():
            try:
                return torch.load(str(cache_file))
            except Exception as e:
                print(f"Warning: failed to load cached HCP timeseries for {subject_id}: {e}")
                try:
                    cache_file.unlink()
                except Exception:
                    pass

        fmri_path = self._find_nifti_for_subject(subject_id)
        if fmri_path is None:
            raise FileNotFoundError(f"HCP NIfTI not found for subject/sample {subject_id} in {self.nifti_dir}")

        fmri_img = nib.load(str(fmri_path))
        timeseries = self.masker.fit_transform(fmri_img)
        timeseries = torch.from_numpy(timeseries).float()
        try:
            torch.save(timeseries, str(cache_file))
        except Exception as e:
            print(f"Warning: failed to cache HCP timeseries for {subject_id}: {e}")
        return timeseries

    def __len__(self):
        if self.current_indices is not None:
            return len(self.current_indices)
        return len(self.subject_list)

    def __getitem__(self, idx):
        if self.current_indices is not None:
            idx = self.current_indices[idx]
        subject_id = str(self.subject_list[idx])
        timeseries = self._load_and_process_fmri(subject_id)

        label_val = 0
        site = None
        site_index = None
        if self.labels_df is not None:
            row = self.labels_df[self.labels_df[self.subject_column].astype(str) == subject_id]
            if not row.empty:
                row = row.iloc[0]
                if self.label_column in self.labels_df.columns:
                    raw = row[self.label_column]
                    try:
                        raw_i = int(raw)
                    except Exception:
                        raw_i = raw
                    label_val = int(self.label_mapping.get(raw_i, 0))
                if self.site_column is not None and self.site_mapping is not None:
                    site_raw = row[self.site_column]
                    site = str(site_raw)
                    site_index = int(self.site_mapping.get(site_raw, -1))

        result = {
            'subject_id': subject_id,
            'timeseries': timeseries,
            'label': torch.tensor(label_val, dtype=torch.long)
        }
        if site is not None:
            result['site'] = site
            result['site_index'] = torch.tensor(site_index, dtype=torch.long)
        return result
