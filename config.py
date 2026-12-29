import argparse

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='Brain Connectivity Analysis')

    # 数据集参数（三选一）
    parser.add_argument('--dataset', type=str, choices=['abide', 'adni', 'ppmi', 'hcp'], default='abide',
                        help='选择数据集: abide, adni, ppmi, hcp')

    # 路径与模板
    parser.add_argument('--sourcedir', type=str, default='data',
                        help='数据根目录（包含 img/, labels.csv 等）')
    parser.add_argument('--nifti-dir', type=str, default='img',
                        help='NIfTI 文件所在子目录（相对于 sourcedir）')
    parser.add_argument('--recursive-nifti', action='store_true',
                        help='递归扫描 NIfTI 文件，HCP 预训练数据常用')
    parser.add_argument('--nifti-glob', type=str, default='*.nii*',
                        help='HCP NIfTI 扫描匹配模式，如 *rfMRI_REST*.nii.gz')
    parser.add_argument('--label-csv', type=str, default='labels.csv',
                        help='标签CSV文件名（相对于 sourcedir）')
    parser.add_argument('--label-column', type=str, default='DX_GROUP',
                        help='标签列名（ABIDE: DX_GROUP, ADNI: DX, PPMI: DX 等）')
    parser.add_argument('--subject-column', type=str, default='subject_id',
                        help='受试者ID列名（如 subject_id、SUB_ID、FILE_ID 等）')
    parser.add_argument('--roi', type=str, default='schaefer',
                        choices=['schaefer', 'aal', 'destrieux', 'harvard_oxford'],
                        help='ROI模板类型')

    # 窗口/动态FC参数（若下游需要）
    parser.add_argument('--window-size', type=int, default=50, help='时间窗大小')
    parser.add_argument('--window-stride', type=int, default=3, help='时间窗滑动步长')
    parser.add_argument('--stride', type=int, default=3, help='兼容参数名：时间窗滑动步长')

    # REDGSL / DG-Mamba 模型与训练参数
    parser.add_argument('--model-type', type=str, choices=['redgsl', 'dgmamba'], default='redgsl',
                        help='选择模型类型: redgsl 或 dgmamba')
    parser.add_argument('--hidden-dim', type=int, default=64, help='隐藏维度大小')
    parser.add_argument('--batch-size', type=int, default=2, help='批大小')
    parser.add_argument('--num-epochs', type=int, default=30, help='训练轮数')

    # 事件分割与图构建参数
    parser.add_argument('--use-event-segmentation', action='store_true',
                        help='使用事件分割而非固定滑窗')
    parser.add_argument('--no-event-segmentation', action='store_false', dest='use_event_segmentation',
                        help='关闭事件分割')
    parser.set_defaults(use_event_segmentation=True)
    parser.add_argument('--segmentation-mode', type=str, choices=['hmm', 'cap_cluster'], default='hmm',
                        help='事件分割模式: hmm 或 cap_cluster')
    parser.add_argument('--n-states', type=int, default=6, help='HMM隐状态数或CAP聚类数')
    parser.add_argument('--min-gap', type=int, default=3, help='合并相邻状态/事件的最小间隔')
    parser.add_argument('--cap-z', type=float, default=1.5, help='CAP聚类的激活阈值')
    parser.add_argument('--max-segments', type=int, default=10, help='REDGSL的最大时间段数')
    parser.add_argument('--topk', type=int, default=10, help='每个节点保留的相关边数量（Fisher z后）')

    # 其他参数
    parser.add_argument('--k-fold', type=int, default=5, help='交叉验证折数')
    parser.add_argument('--output-dir', type=str, default='results', help='结果输出目录')
    parser.add_argument('--num-subjects', type=int, default=-1, help='要处理的受试者数量，-1表示全部')
    parser.add_argument('--graph-cache-dir', type=str, default=None, help='动态图缓存目录（相对于 sourcedir 或绝对路径）')
    parser.add_argument('--cache-graphs', action='store_true', help='启用动态图序列缓存')

    return parser.parse_args()

def setup_environment(args):
    """设置运行环境"""
    import os
    import torch
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    return device 
