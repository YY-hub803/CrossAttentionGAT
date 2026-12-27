"""分站点 IG 分析。可直接运行，或在项目根目录执行以下命令。

python -m src.explain.explain --target TN --sites 0 --plot
python -m src.explain.explain --target TN_FLUX --mode both --steps 64
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs import ConfigLoader
from src.explain.local_explainer import GlobalExplanation, LocalExplanation
from src.models import C2WGATModel
from src.utils.get_set_loader import HeteroDataset
from src.utils.load_data import load_siteInfo, load_timeSeries, load_data


# ==================== 目标变量设置（可在此切换）====================
TARGET_VARIABLE = 'TN'          # 'TN' 浓度，'TN_FLUX' 通量
TARGET_SITES = None             # None 为全部有效站点，也可填 [0, 1, 2]（从 0 开始）
N_STEPS = 64                    # IG 积分步数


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


def load_test_data(cfg, stats):
    water_nm, city_nm, num_cities, num_water_nodes = load_siteInfo(cfg)
    full_date_range, date_length = load_timeSeries(cfg)
    data = load_data(cfg, full_date_range, date_length, num_cities, num_water_nodes)
    if stats['target_names'] != data['target_names']:
        raise ValueError("训练统计量与当前预测目标不匹配，请检查模型目录")

    # 使用训练时保存的年份、掩码和标准化参数，不重新划分或写入训练数据。
    test_years = set(stats['test_years']) - set(stats['val_years'])
    test_idx = np.flatnonzero(full_date_range.year.isin(test_years))
    dates = full_date_range[test_idx].strftime('%Y-%m').tolist()

    def normalize(x, key):
        mean = torch.as_tensor(stats[key + '_mean'], dtype=x.dtype)
        std = torch.as_tensor(stats[key + '_std'], dtype=x.dtype)
        return (x[:, test_idx] - mean) / std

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


def save_results(explainer, name, metadata, result_folder, n_steps, plot):
    results_node, sample_importance, result_t = explainer.explain(n_steps=n_steps)
    feature_names = metadata['features']
    water, city = feature_names['water'], feature_names['city_dyn']
    groups = ['water'] if name == 'global' else ['self', 'other']
    columns = [f'{g}_{v}' for g in groups for v in water] + [f'city_{v}' for v in city]
    sample_importance.update(metadata, columns=columns, target_water_idx=explainer.target_water_idx,
                             n_steps=n_steps)

    delta = np.abs(sample_importance['convergence_delta'])
    if not np.isfinite(delta).all():
        raise ValueError(f"{name} 的积分误差非有限值，请检查输入和模型权重")
    print(f"{name} | IG 完整性误差绝对值：均值 {delta.mean():.5f}，最大 {delta.max():.5f}")
    for prefix, obj in [('results', results_node), ('importance', sample_importance),
                        ('results_t', result_t)]:
        with open(result_folder / f'{prefix}_{name}.pkl', 'wb') as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)

    if plot:
        explain_vis = result_folder / 'vis'
        explain_vis.mkdir(exist_ok=True)
        label = 'Global' if name == 'global' else f"COMID {metadata['water_nm'][name]}"
        title = f"{metadata['target']} · {label}"
        explainer.plot_features_importance(results_node, name, feature_names, explain_vis, title=title)
        if name != 'global':
            explainer.plot_node_pie(results_node, name, explain_vis, title=title)
            explainer.plot_node_seq(result_t, name, explain_vis, metadata['dates'], title=title)


def main():
    parser = argparse.ArgumentParser(description="C2WGATModel 测试期 IG 分析")
    parser.add_argument('--target', choices=['TN', 'TN_FLUX'], default=TARGET_VARIABLE)
    parser.add_argument('--sites', nargs='+', type=int, default=TARGET_SITES,
                        help='分站点分析的水站下标，从 0 开始，默认全部有效站点')
    parser.add_argument('--mode', choices=['local', 'global', 'both'], default='local',
                        help='分站点、全局或两者。全局始终解释所有有效站点输出之和')
    parser.add_argument('--steps', type=int, default=N_STEPS, help='IG 积分步数，默认 %(default)s')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--plot', action='store_true', help='同时保存 PNG 图')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps 必须为正整数")
    if args.device == 'cpu':
        torch.set_num_threads(1)  # 小图逐月反传，减少多线程调度开销

    cfg = load_config(args.target)
    tc = cfg.get('train_config')
    model_dir = Path(cfg.get('output_dir')) / f"{tc['model']}_H{tc['hidden']}_{tc['tag']}"
    stats_path = model_dir / 'train_stats.json'
    if not stats_path.exists():
        stats_path = Path(cfg.get('base_dir')) / 'data' / 'dataset' / 'train_stats.json'
    with open(stats_path, encoding='utf-8') as f:
        stats = json.load(f)

    dataset, water_nm, city_nm, dates, features, static_dim = load_test_data(cfg, stats)
    target_var_idx = stats['target_names'].index(args.target)
    # 掩码只决定要解释哪些输出，不删除作为输入的低流量节点。
    keep = np.asarray(stats['site_mask'], dtype=bool)
    if args.target in cfg.get('loss_unmask_targets', []):
        keep = np.ones(len(water_nm), dtype=bool)
    if keep.shape != (len(water_nm),) or not keep.any():
        raise ValueError("有效站点掩码为空或长度与水站数不匹配")
    valid_indices = np.flatnonzero(keep).tolist()
    target_sites = valid_indices if args.sites is None else args.sites
    if args.mode != 'global':
        invalid = sorted(set(target_sites) - set(valid_indices))
        if invalid:
            parser.error(f"{args.target} 站点下标越界或被低流量掩码排除：{invalid}")

    model = load_model(cfg, dataset, static_dim, model_dir, args.device)
    edge_index_dict = dataset.edge_index_dict
    result_folder = model_dir / f'IG_explain_{args.target}'
    result_folder.mkdir(parents=True, exist_ok=True)
    print(f"目标 {args.target} | 测试期 {len(dates)} 个月 | 有效站点 {len(valid_indices)} 个")
    print(f"结果目录：{result_folder}")
    metadata = dict(target=args.target, dates=dates, water_nm=water_nm.tolist(),
                    city_nm=city_nm.tolist(), features=features, static_dim=static_dim,
                    valid_indices=valid_indices,
                    target_transform=cfg.get('target_transform'), target_eps=cfg.get('target_eps'))

    ######################### 分站点重要性 #########################
    if args.mode in ('local', 'both'):
        for target_idx in target_sites:
            local_explainer = LocalExplanation(model, dataset, edge_index_dict,
                                               target_idx, target_var_idx, args.device)
            save_results(local_explainer, target_idx, metadata, result_folder, args.steps, args.plot)

    ######################### 全局重要性 #########################
    if args.mode in ('global', 'both'):
        global_explainer = GlobalExplanation(model, dataset, edge_index_dict,
                                             target_var_idx, args.device, valid_indices)
        save_results(global_explainer, 'global', metadata, result_folder, args.steps, args.plot)


if __name__ == '__main__':
    main()
