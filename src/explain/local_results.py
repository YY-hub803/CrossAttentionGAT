"""按目标站生成特征叠加图、地图表和城市入河明细，可直接从逐站 NPZ 重绘。"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain.ig_results import RAW, archive_dir, archive_range, export_features, rank_features, save_table


def select_sites(meta, sites=None, comids=None):
    """计算与重绘使用同一套目标站下标和掩码。"""
    if sites is not None and comids is not None:
        raise ValueError('SITES 和 COMIDS 只能指定一项')
    valid = np.flatnonzero(meta['keep']).tolist()
    if comids is not None:
        lookup = {str(name): i for i, name in enumerate(meta['water_nm'])}
        names = [str(x) for x in np.atleast_1d(comids)]
        missing = set(names) - lookup.keys()
        if missing:
            raise ValueError(f'找不到 COMID {sorted(missing)}')
        sites = [lookup[name] for name in names]
    if sites is None:
        return valid
    chosen = np.atleast_1d(sites)
    if not chosen.size or chosen.ndim != 1 or chosen.dtype.kind not in 'iu':
        raise ValueError('请提供水站下标或 COMID，全部站点请设置为 None')
    invalid = set(chosen.tolist()) - set(valid)
    if invalid:
        raise ValueError(f"{meta['target']} 站点下标越界或被掩码排除 {sorted(invalid)}")
    return sorted(set(chosen.tolist()))


def select_archives(folder, target, steps, sites=None, comids=None):
    """根据 NPZ 中的站点顺序选文件。请求全站时检查缺失，避免将部分结果当成全站。"""
    first = next(folder.glob(f'{target}_*_ig.npz'), None)
    if first is None:
        raise FileNotFoundError(f'{folder} 缺少 {target} 的逐站 NPZ，请先计算 IG')
    with np.load(first, allow_pickle=False) as meta:
        if str(meta['target']) != target or int(meta['n_steps']) != steps:
            raise ValueError(f'{first} 与当前变量或积分步数不匹配')
        ids = meta['water_nm']
        selected = select_sites(meta, sites, comids)
    paths = [folder / f'{target}_{ids[i]}_ig.npz' for i in selected]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'缺少 {len(missing)} 个站点的 IG 文件，例如 {missing[0]}，请检查筛选范围')
    return paths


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


def export_results(paths, plot=True, lang='zh', linear=False, *, time_range=None):
    """一次处理一个模型。部分站点另存带 selected 标志的汇总表，防止覆盖全站表。"""
    frames = {}
    first = None
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if first is None:
            first = data
            root = archive_dir(path, data, local=True)
            if time_range is None:
                time_range = archive_range(data)
        if archive_range(data) != time_range:
            raise ValueError(f'{path} 的时间范围与本批次不一致，请分别导出')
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
        export_features(root, data, tables['feature_ranking'], points, plot, lang, linear)
    if first is None:
        raise ValueError('没有找到局部 IG 的 NPZ 文件')
    stem = str(first['target'])
    if len(seen) != int(first['keep'].sum()):
        stem += '_selected'
    for key, tables in frames.items():
        table = pd.concat(tables, ignore_index=True).sort_values('target_idx', kind='stable')
        save_table(root, key, stem, table)
    print(f'已汇总 {len(seen)} 个目标站，分站点解释结果已保存至 {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='按模型从局部 NPZ 重绘或汇总地图表')
    parser.add_argument('paths', type=Path, nargs='+', help='同一模型的变量目录、原始IG结果目录或逐站 NPZ 路径')
    parser.add_argument('--no-plot', action='store_true')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh')
    parser.add_argument('--linear', action='store_true')
    args = parser.parse_args()
    files = []
    for path in args.paths:
        if (path / RAW).is_dir():
            path = path / RAW
        files.extend(sorted(path.glob('*_ig.npz')) if path.is_dir() else [path])
    export_results(files, not args.no_plot, args.lang, args.linear)
