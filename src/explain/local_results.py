"""按目标站生成特征叠加图、地图表和城市入河明细，可直接从逐站 NPZ 重绘。"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain.feature_plots import (
    AVAILABLE, CJK_FONT, INK, make_figure, rank_features, swarm_offsets)
from matplotlib import patheffects, pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator


def by_source(data, w, c):
    """把水站特征和城市边特征对齐到 [来源水站, 特征]。"""
    n = len(data['water_nm'])
    water = np.zeros((n, w.shape[1]))
    city = np.zeros((n, c.shape[1]))
    water[data['source']] = w
    np.add.at(city, data['entry'], c)
    return np.concatenate([water, city], axis=1)


def summarize(data):
    """按月平均贡献强度和带符号净贡献分别统计。所有百分比以同一目标站为分母。"""
    i = int(data['site'])
    ids = data['water_nm']
    xy = data['xy']
    source, entry = data['source'], data['entry']
    dates = data['dates']
    w, c = data['water_ig'], data['city_ig']
    abs_w = np.abs(w).mean(axis=0, dtype=float)
    abs_c = np.abs(c).mean(axis=0, dtype=float)
    mass = by_source(data, abs_w, abs_c)
    signed = by_source(data, w.mean(axis=0, dtype=float), c.mean(axis=0, dtype=float))
    total = mass.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f'站点 {ids[i]} 的绝对贡献总量为零或非有限值，无法归一化')
    scale = 100.0 / total

    # 全部来源合并到同一组特征中。先逐个输入取绝对值，再沿来源求和，和地图口径一致。
    ranking, points = rank_features(data)
    names = list(data['water_features']) + list(data['city_features'])
    ranking = ranking.set_index('feature').loc[names].reset_index()
    ranking['mean_abs_ig'] = mass.sum(axis=0)
    ranking['mean_signed_ig'] = signed.sum(axis=0)
    ranking['share_pct'] = ranking['mean_abs_ig'] * scale
    groups = ranking['group'].to_numpy()
    ranking = ranking.sort_values('share_pct', ascending=False, kind='stable').reset_index(drop=True)
    ranking['rank'] = np.arange(1, len(ranking) + 1)

    # 保留所有来源水站（包括不可达站），便于用 COMID 连接底图。
    idx = np.arange(len(ids))
    def location(j):
        return dict(source_idx=j, source_comid=ids[j], source_lon=xy[j, 0], source_lat=xy[j, 1],
                    is_local=j == i, reachable=data['hops'][j] >= 0, hops=data['hops'][j])

    site_map = pd.DataFrame(location(idx))
    metrics = {}
    for key, mask in [('internal', groups == '内源'), ('natural', groups == '自然因素'),
                      ('human', groups == '人为因素'), ('external', groups != '内源'),
                      ('total', np.ones(len(groups), dtype=bool))]:
        strength = mass[:, mask].sum(axis=1)
        metrics[key + '_pct'] = strength * scale
        metrics[key + '_abs_ig'] = strength
        metrics[key + '_signed_ig'] = signed[:, mask].sum(axis=1)
    site_map = pd.concat([site_map, pd.DataFrame(metrics)], axis=1)
    scope = pd.DataFrame([
        dict(scope=label, **{key: v[sel].sum() for key, v in metrics.items()})
        for label, sel in [('local', idx == i), ('other', idx != i)]])

    # 一个来源站每个特征一行。城市明细保留真正进入该站的边，EID 与文件行号分别记录。
    j = np.repeat(source, len(names))
    source_features = pd.DataFrame(dict(
        **location(j), feature=np.tile(names, len(source)), group=np.tile(groups, len(source)),
        mean_abs_ig=mass[source].ravel(), mean_signed_ig=signed[source].ravel(),
        share_pct=mass[source].ravel() * scale))
    cities = pd.DataFrame(dict(
        **location(entry), edge_row=data['edge_row'], edge_id=data['edge_ids'][data['edge_row']],
        city_idx=data['city_idx'], city_name=data['city_nm'][data['city_idx']],
        human_abs_ig=abs_c.sum(axis=1), human_signed_ig=c.sum(axis=2, dtype=float).mean(axis=0),
        human_pct=abs_c.sum(axis=1) * scale))
    for k, name in enumerate(data['city_features']):
        cities[name + '_pct'] = abs_c[:, k] * scale

    check = pd.DataFrame(dict(month=dates, prediction_diff=data['prediction_diff'].astype(float),
                              sum_signed_ig=w.sum((1, 2), dtype=float) + c.sum((1, 2), dtype=float),
                              convergence_delta=data['convergence_delta']))
    np.testing.assert_allclose([site_map.total_pct.sum(), ranking.share_pct.sum(),
                                source_features.share_pct.sum(), scope.total_pct.sum()], 100)
    np.testing.assert_allclose(cities.human_pct.sum(), site_map.human_pct.sum(), atol=1e-9)
    np.testing.assert_allclose(check.sum_signed_ig - check.prediction_diff, check.convergence_delta,
                               atol=1e-8)
    tables = dict(feature_ranking=ranking, source_map=site_map, local_vs_other=scope,
                  source_features=source_features, city_entries=cities, completeness=check)
    info = dict(target=str(data['target']), target_idx=i, target_comid=ids[i],
                target_lon=xy[i, 0], target_lat=xy[i, 1])
    for table in tables.values():
        for key, value in reversed(list(info.items())):
            table.insert(0, key, value)
    return tables, points


def plot_site(data, ranking, points, folder, lang='zh', linear=False):
    """复用已确定的全局图样式，按单站 IG 的实际范围调整横轴。"""
    folder.mkdir(parents=True, exist_ok=True)
    site = int(data['site'])
    comid = data['water_nm'][site]
    target = str(data['target'])
    name = f'{target}_{comid}_ig_overlay'
    if lang == 'en':
        name += '_en'
    if linear:
        name += '_linear'
    zh = lang == 'zh' and CJK_FONT is not None
    latin = next((f for f in ('Times New Roman', 'Liberation Serif') if f in AVAILABLE), 'DejaVu Serif')
    with plt.rc_context({'font.family': [latin, CJK_FONT] if zh else [latin],
                         'font.size': 7.5, 'pdf.fonttype': 42, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.labelsize': 9.2, 'axes.linewidth': 0.75,
                         'axes.edgecolor': INK, 'savefig.facecolor': 'white'}):
        fig = make_figure(ranking, points, target, linear, lang)
        try:
            top, bottom, _ = fig.axes
            label = '特征贡献占比（%）' if zh else 'Feature contribution (%)'
            top.set_xlabel(f'COMID {comid}   ·   {label}', labelpad=6)
            peak = max(float(np.abs(v).max()) for _, v in points.values())
            limit = peak * 1.09
            # 局部贡献的量级比全局小。刻度保持真实数值，蜂群只调整纵向密度。
            if linear:
                bottom.xaxis.set_major_locator(MaxNLocator(nbins=9, symmetric=True))
            else:
                width = 10.0 ** np.floor(np.log10(limit)) / 10
                bottom.set_xscale('asinh', linear_width=width)
                positive = width * np.array([1, 3, 10, 30, 100])
                positive = positive[positive <= limit]
                ticks = np.r_[-positive[::-1], 0, positive]
                bottom.set_xticks(ticks, [f'{v:g}'.replace('-', '−') for v in ticks])
                bottom.minorticks_off()
            bottom.set_xlim(-limit, limit)
            transform = bottom.xaxis.get_transform().transform
            for i, cloud in enumerate(bottom.collections):
                xy = cloud.get_offsets().copy()
                xy[:, 1] = i + swarm_offsets(0.5 + 0.5 * transform(xy[:, 0]) / transform(limit))
                cloud.set_offsets(xy)
                cloud.set_sizes([5.0 if len(xy) <= 180 else 3.1])
            fig.savefig(folder / f'{name}.png', dpi=600)
            for text in fig.findobj(Text):
                if any('\u4e00' <= c <= '\u9fff' for c in text.get_text()):
                    text.set_path_effects([patheffects.Normal()])
            fig.savefig(folder / f'{name}.pdf', dpi=600)
        finally:
            plt.close(fig)


def export_results(paths, plot=True, lang='zh', linear=False):
    """一次处理一个模型。部分站点另存子目录，防止覆盖全站表。"""
    frames = {}
    first = None
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if first is None:
            first = data
            root = Path(path).parent
        for key in ('target', 'water_nm', 'city_nm', 'dates', 'keep', 'water_features',
                    'city_features', 'n_steps', 'xy'):
            if not np.array_equal(first[key], data[key]):
                raise ValueError(f'文件 {path} 的 {key} 与本批次不一致，请分别导出')
        site = int(data['site'])
        if site in seen or not data['keep'][site]:
            raise ValueError(f'目标站重复或不在有效站点中：{site}')
        seen.add(site)
        tables, points = summarize(data)
        for key, table in tables.items():
            frames.setdefault(key, []).append(table)
        if plot:
            plot_site(data, tables['feature_ranking'], points, root / 'figures', lang, linear)
    if first is None:
        raise ValueError('没有找到局部 IG 的 NPZ 文件')
    folder = root / 'tables'
    if len(seen) != int(first['keep'].sum()):
        folder = root / 'selected_tables'
    folder.mkdir(parents=True, exist_ok=True)
    for key, tables in frames.items():
        table = pd.concat(tables, ignore_index=True).sort_values('target_idx', kind='stable')
        table.to_csv(folder / f"{first['target']}_{key}.csv", index=False, encoding='utf-8-sig')
    print(f'已汇总 {len(seen)} 个目标站，表格目录 {folder}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='按模型从局部 NPZ 重绘或汇总地图表')
    parser.add_argument('paths', type=Path, nargs='+', help='一个模型的 local_ig 目录或逐站 NPZ 路径')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh')
    parser.add_argument('--linear', action='store_true')
    args = parser.parse_args()
    files = []
    for path in args.paths:
        files.extend(sorted(path.glob('*_ig.npz')) if path.is_dir() else [path])
    export_results(files, not args.no_plot, args.lang, args.linear)
