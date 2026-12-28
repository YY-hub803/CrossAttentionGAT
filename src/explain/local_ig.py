"""逐站解释 C2WGATModel 的月预测，保留城市信息进入河网的水站。

python -m src.explain.local_ig --target TN --sites 31 97
python -m src.explain.local_ig --target TN_FLUX --comids 43090767
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain.global_feature_ig import compute_global_ig, load_experiment, resolve_device
from src.explain.ig_results import N_STEPS, RAW, TIME_RANGES, result_dir
from src.explain.local_results import export_results, select_sites
from src.models.c2w_gat import EDGE_CITY_WATER, EDGE_WATER
from src.utils.get_set_loader import HeteroDataset


def source_hops(water_edges, n, layers):
    """[目标站, 来源站] 沿有向河网的最短跳数，-1 表示在模型层数内不可达。"""
    src, dst = water_edges.cpu().numpy()
    hops = np.full((n, n), -1, dtype=int)
    np.fill_diagonal(hops, 0)
    for distance in range(1, layers + 1):
        targets, edges = np.where(hops[:, dst] == distance - 1)
        upstream = src[edges]
        new = hops[targets, upstream] < 0
        hops[targets[new], upstream[new]] = distance
    return hops


def independent_groups(hops, sites):
    """来源站集合互不相交的目标可共用一次反传，由各自来源索引精确分离。"""
    reachable = hops >= 0
    overlap = reachable @ reachable.T
    groups = []
    for i in sorted(sites, key=lambda j: -int(overlap[j].sum())):
        for group in groups:
            if not overlap[i, group].any():
                group.append(i)
                break
        else:
            groups.append([i])
    return groups


def split_city_inputs(dataset):
    """为每条城市→水站边复制一份输入。复制值同步插值，梯度按边独立保留。"""
    edges = dict(dataset.edge_index_dict)
    city, station = edges[EDGE_CITY_WATER]
    # 城市编码逐行执行，softmax 按接收水站计算。保留原始边顺序和每条边的偏置。
    edges[EDGE_CITY_WATER] = torch.stack([torch.arange(len(city)), station])
    expanded = HeteroDataset(dataset.x_water, dataset.y_water, dataset.x_city[city], {}, edges)
    return expanded, city.numpy(), station.numpy()


@torch.no_grad()
def prediction_difference(model, dataset, expanded, channel):
    """在所选月份核对原图和拆边图的输出，同时计算原模型的 F(x)-F(0)。"""
    pred = model(dataset)[:, :, channel]
    torch.testing.assert_close(model(expanded)[:, :, channel], pred, atol=2e-5, rtol=2e-5)
    zero = dataset[0]
    zero['water'].x = torch.zeros_like(zero['water'].x)
    zero['city'].x_dyn = torch.zeros_like(zero['city'].x_dyn)
    return (pred - model([zero])[:, :, channel]).cpu().numpy()


def load_run(target, device, time_range='test'):
    cfg, model, ds, meta = load_experiment(target, device, time_range)
    water = meta['water_nm']
    # 坐标和节点索引按 COMID 匹配，避免依赖地图文件里的行号。
    info = cfg.get('info_config')
    wp = pd.read_csv(info['water_points'], dtype={'COMID': str}, encoding='utf-8-sig')
    xy = wp.set_index('COMID', verify_integrity=True).loc[water, ['lon', 'lat']].to_numpy(float)
    if not np.isfinite(xy).all():
        raise ValueError('存在缺失的站点坐标')
    edges = pd.read_csv(info['city_to_water'], encoding='utf-8-sig')
    np.testing.assert_array_equal(edges[['src', 'dst']].to_numpy(), ds.edge_index_dict[EDGE_CITY_WATER].T.numpy())
    meta.update(xy=xy, layers=model.gat_layers, edge_ids=edges['EID'].to_numpy(dtype=int))
    return model, ds, meta


def compute_sites(model, ds, meta, folder, sites, steps, device):
    """保存每个目标站的有效来源、两类输入、有符号 IG 和逐月完整性误差。"""
    folder.mkdir(parents=True, exist_ok=True)
    hops = source_hops(ds.edge_index_dict[EDGE_WATER], ds.num_water_nodes, model.gat_layers)
    expanded, city, station = split_city_inputs(ds)
    difference = prediction_difference(model, ds, expanded, meta['channel'])
    groups = independent_groups(hops, sites)
    print('复用全局积分函数，进度条下方显示组内合计误差。逐站逐月误差见 NPZ 或 completeness 表。')
    paths = {}
    for number, targets in enumerate(groups, 1):
        print(f"目标站分组 {number}/{len(groups)}，共 {len(targets)} 站", flush=True)
        # 使用与全局版相同的零基线和 Gauss–Legendre 积分。组内任一输入只影响一个目标。
        result = compute_global_ig(model, expanded, targets, meta['channel'], steps, device)
        for i in targets:
            source = np.flatnonzero(hops[i] >= 0)
            edge = np.flatnonzero(hops[i, station] >= 0)
            w = result['water_ig'][:, source]
            c = result['city_ig'][:, edge]
            total = w.sum((1, 2), dtype=float) + c.sum((1, 2), dtype=float)
            path = folder / f"{meta['target']}_{meta['water_nm'][i]}_ig.npz"
            np.savez_compressed(
                path, **meta, site=i, n_steps=steps, source=source, hops=hops[i],
                city_idx=city[edge], entry=station[edge], edge_row=edge,
                water_ig=w, city_ig=c, water_value=result['water_value'][:, source],
                city_value=result['city_value'][:, edge], prediction_diff=difference[i],
                convergence_delta=total - difference[i])
            paths[i] = path
    return [paths[i] for i in sites]


def run_local(target, folder, steps=N_STEPS, device='auto', sites=None, comids=None, time_range='test'):
    """只计算选中的目标站。来源站始终保留完整河网。"""
    device = resolve_device(device)
    model, ds, meta = load_run(target, device, time_range)
    selected = select_sites(meta, sites, comids)
    paths = compute_sites(model, ds, meta, Path(folder), selected, steps, device)
    print(f'已完成 {len(paths)} 站，分站点 IG 已保存至 {folder}')
    return paths


def main():
    parser = argparse.ArgumentParser(description='按水站计算局部 IG，默认分析所有有效站点')
    parser.add_argument('--target', choices=['TN', 'TN_FLUX'], default='TN')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--sites', type=int, nargs='+', help='水站下标，从 0 开始')
    selection.add_argument('--comids', nargs='+', help='waterPoints.csv 中的 COMID')
    parser.add_argument('--time-range', choices=TIME_RANGES, default='test', help='test 测试集，full 完整时间序列')
    parser.add_argument('--steps', type=int, default=N_STEPS)
    parser.add_argument('--device', default='auto')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh', help='图中文字，默认中文')
    parser.add_argument('--linear', action='store_true', help='蜂群图改用线性横轴')
    parser.add_argument('--compute-only', action='store_true', help='只保存逐站 NPZ，稍后统一制表和绘图')
    parser.add_argument('--no-plot', action='store_true', help='只导出数据表和 NPZ')
    args = parser.parse_args()
    folder = result_dir(args.target, local=True, steps=args.steps, time_range=args.time_range)
    paths = run_local(args.target, folder / RAW, args.steps, args.device, args.sites, args.comids,
                      time_range=args.time_range)
    if not args.compute_only:
        export_results(paths, plot=not args.no_plot, lang=args.lang, linear=args.linear)


if __name__ == '__main__':
    main()
