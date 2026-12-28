"""全局特征贡献占比与 IG 蜂群叠加图。

python -m src.explain.global_feature_ig --target TN
python -m src.explain.global_feature_ig --target TN_FLUX
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from torch_geometric.data import HeteroData
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import ConfigLoader
from src.explain.ig_results import N_STEPS, RAW, TIME_RANGES, export_global_results, range_name, result_dir
from src.models import C2WGATModel
from src.utils.get_set_loader import HeteroDataset
from src.utils.load_data import load_siteInfo, load_timeSeries, load_data


def load_config(target):
    cfg = ConfigLoader(variable=target)
    base = cfg.get('base_dir')
    if not Path(base).is_dir():
        # 克隆仓库后原电脑的盘符可能不存在，仅在内存中将配置路径切换到项目根目录。
        def relocate(item):
            if isinstance(item, dict):
                return {k: relocate(v) for k, v in item.items()}
            if isinstance(item, list):
                return [relocate(v) for v in item]
            if isinstance(item, str) and item.startswith(base):
                return str(ROOT) + item[len(base):]
            return item

        cfg.config = relocate(cfg.config)
    return cfg


def month_indices(dates, stats, time_range):
    """按配置时间轴选月份，测试集沿用训练时记录的划分。"""
    label = range_name(time_range)
    if time_range == 'full':
        indices = np.arange(len(dates))
    else:
        test_years = set(stats['test_years']) - set(stats['val_years'])
        indices = np.flatnonzero(dates.year.isin(test_years))
    if not len(indices):
        raise ValueError(f'{label}没有可解释的月份，请检查时间轴和训练年份')
    return indices


def load_ig_data(cfg, stats, time_range='test'):
    water_nm, city_nm, num_cities, num_water_nodes = load_siteInfo(cfg)
    full_date_range, date_length = load_timeSeries(cfg)
    data = load_data(cfg, full_date_range, date_length, num_cities, num_water_nodes)
    if stats['target_names'] != data['target_names']:
        raise ValueError("训练统计量与当前预测目标不匹配，请检查模型目录")

    # 两种范围共用训练期统计量，零基线含义不变。水站、城市和标签取相同月份。
    idx = month_indices(full_date_range, stats, time_range)
    dates = full_date_range[idx].strftime('%Y-%m').tolist()

    def normalize(x, key):
        mean = torch.as_tensor(stats[key + '_mean'], dtype=x.dtype)
        std = torch.as_tensor(stats[key + '_std'], dtype=x.dtype)
        return (x[:, idx] - mean) / std

    # 主模型只读取边索引，交叉注意力中的每条边偏置随模型权重一起恢复。
    dataset = HeteroDataset(
        normalize(data['X'], 'x'), normalize(data['Y'], 'y'),
        normalize(data['X_city'], 'x_city'), {}, data['edge_index'])

    # 与 load_water_data 和 load_static 一致，先按文件和表头顺序拼接静态列。
    static_cols = [str(c).strip() for path in cfg.get('ws_x').values()
                   for c in pd.read_csv(path, nrows=0, encoding='utf-8-sig').columns]
    static_cols = [c for c in static_cols if c not in cfg.get('static_exclude', [])]
    dynamic_cols = [c for c in cfg.get('wq_x') if c not in cfg.get('input_exclude', [])]
    features_nm_dict = {'water': static_cols + dynamic_cols, 'city_dyn': list(cfg.get('se_x'))}
    if (len(static_cols) != data['static_dim']
            or len(features_nm_dict['water']) != dataset.x_water.size(-1)
            or len(features_nm_dict['city_dyn']) != dataset.x_city.size(-1)):
        raise ValueError("特征名与模型输入维数不一致，请检查配置中新增的特征")

    return dataset, water_nm, city_nm, dates, features_nm_dict, data['static_dim']


def load_model(cfg, dataset, static_dim, model_dir, device):
    tc = cfg.get('train_config')
    model = C2WGATModel(
        water_dyn_feat=dataset.x_water.size(-1),
        city_dyn_feat=dataset.x_city.size(-1),
        hidden_size=tc['hidden'], output_size=dataset.y_water.size(-1),
        drop_rate=tc['dropout'], gat_layers=tc['gat_layers'],
        edge_index_dict=dataset.edge_index_dict,
        static_feat_dim=static_dim, static_embed_dim=cfg.get('static_embed_dim'),
        site_calibration=cfg.get('site_calibration'),
        num_water_nodes=dataset.num_water_nodes, device=device)
    state = torch.load(model_dir / 'best_state.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)


def resolve_device(device):
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if torch.device(device).type == 'cpu':
        torch.set_num_threads(1)
    return device


def load_experiment(target, device, time_range='test'):
    """统一读取两个解释范围使用的模型、解释月份和有效站点。"""
    cfg = load_config(target)
    tc = cfg.get('train_config')
    folder = Path(cfg.get('output_dir')) / f"{tc['model']}_H{tc['hidden']}_{tc['tag']}"
    stats_path = folder / 'train_stats.json'
    if not stats_path.exists():
        stats_path = Path(cfg.get('base_dir')) / 'data' / 'dataset' / 'train_stats.json'
    with open(stats_path, encoding='utf-8') as f:
        stats = json.load(f)
    ds, water, cities, dates, features, static_dim = load_ig_data(cfg, stats, time_range)
    model = load_model(cfg, ds, static_dim, folder, device)
    keep = np.asarray(stats['site_mask'], dtype=bool)
    if target in cfg.get('loss_unmask_targets', []):
        keep = np.ones(len(water), dtype=bool)
    if keep.shape != (len(water),) or not keep.any() or not dates:
        raise ValueError('请检查解释月份和站点掩码')

    print(f"目标 {target} | {range_name(time_range)} {len(dates)} 个月 | 有效站点 {keep.sum()} 个")
    meta = dict(target=target, channel=stats['target_names'].index(target), dates=dates, time_range=time_range,
                water_nm=water, city_nm=cities, keep=keep, static_dim=static_dim,
                water_features=features['water'], city_features=features['city_dyn'])
    return cfg, model, ds, meta


def compute_global_ig(model, dataset, valid_indices, target_var_idx, n_steps, device):
    """逐月解释有效站点预测之和。保留每个输入节点的特征值和有符号 IG。"""
    edges = {k: v.to(device) for k, v in dataset.edge_index_dict.items()}
    valid = torch.as_tensor(valid_indices, dtype=torch.long, device=device)

    def global_forward(water, city):
        # 每个插值点是一张完整的图。主模型逐月独立，可将这些图当作序列传入。
        frames = []
        for w_x, c_dyn in zip(water, city):
            frame = HeteroData()
            frame['water'].x = w_x
            frame['city'].x_dyn = c_dyn
            for edge_type, edge_index in edges.items():
                frame[edge_type].edge_index = edge_index
            frames.append(frame)
        out = model(frames)  # [水站数, 插值点数, 输出维数]
        return out[valid, :, target_var_idx].sum(dim=0)

    ig = IntegratedGradients(global_forward)
    # 统一为 [月份, 输入节点, 特征]，保持蜂群图每个点的颜色与 IG 坐标一一对应。
    water = dataset.x_water.transpose(0, 1)
    city = dataset.x_city.transpose(0, 1)
    water_ig, city_ig, deltas = [], [], []
    for t in tqdm(range(len(dataset)), desc="全局特征 IG"):
        inputs = (water[t:t + 1].to(device), city[t:t + 1].to(device))
        # 零基线对应训练期预处理后的均值。只沿两类节点输入积分，固定图结构。
        (attr_w, attr_c), delta = ig.attribute(
            inputs=inputs, baselines=tuple(torch.zeros_like(x) for x in inputs),
            n_steps=n_steps, method='gausslegendre', internal_batch_size=16,
            return_convergence_delta=True)
        water_ig.append(attr_w[0].detach().cpu().numpy())
        city_ig.append(attr_c[0].detach().cpu().numpy())
        deltas.append(delta.item())

    if not np.isfinite(deltas).all():
        raise ValueError("IG 完整性误差出现非有限值，请检查输入与模型权重")
    print(f"完整性误差绝对值：均值 {np.mean(np.abs(deltas)):.5f}，最大 {np.max(np.abs(deltas)):.5f}")
    return dict(water_value=water.numpy(), city_value=city.numpy(),
                water_ig=np.stack(water_ig), city_ig=np.stack(city_ig),
                convergence_delta=np.asarray(deltas))


def run_global(target, archive, steps=N_STEPS, device='auto', time_range='test'):
    """计算全局 IG 并写入指定 NPZ，绘图和制表独立执行。"""
    device = resolve_device(device)
    _, model, dataset, meta = load_experiment(target, device, time_range)
    valid_indices = np.flatnonzero(meta['keep'])
    result = compute_global_ig(model, dataset, valid_indices, meta['channel'], steps, device)
    archive = Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(archive, **result, **meta, n_steps=steps, valid_indices=valid_indices)
    print(f'全局 IG 已保存至 {archive}')


def main():
    parser = argparse.ArgumentParser(description="C2WGATModel 全局特征贡献占比与 IG 蜂群叠加图")
    parser.add_argument('--target', choices=['TN', 'TN_FLUX'], default='TN')
    parser.add_argument('--time-range', choices=TIME_RANGES, default='test', help='test 测试集，full 完整时间序列')
    parser.add_argument('--steps', type=int, default=N_STEPS, help='IG 积分步数，默认 %(default)s')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--linear', action='store_true', help='蜂群图改用线性横轴')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh', help='图中文字，默认中文')
    parser.add_argument('--compute-only', action='store_true')
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    folder = result_dir(args.target, local=False, steps=args.steps, time_range=args.time_range)
    archive = folder / RAW / f'{args.target}_ig_attributions.npz'
    run_global(args.target, archive, args.steps, args.device, time_range=args.time_range)
    if not args.compute_only:
        export_global_results(archive, plot=not args.no_plot, linear=args.linear, lang=args.lang)


if __name__ == '__main__':
    main()
