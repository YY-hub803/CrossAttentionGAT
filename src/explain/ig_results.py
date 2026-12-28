"""全局、分站点 IG 共用的输出目录、特征分组与绘图数据表。"""
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'OutPut' / 'IG解释'
N_STEPS = 64
VARIABLES = {'TN': '浓度', 'TN_FLUX': '通量'}
TIME_RANGES = {'test': '测试集', 'full': '完整时间序列'}
RAW = '原始IG结果'
OVERLAY = '特征贡献叠加图'
TABLE_DIRS = {
    'feature_ranking': '特征重要性排序结果',
    'beeswarm': '蜂群图结果',
    'local_vs_other': '本地与其他站点贡献',
    'source_map': '分点贡献地图数据',
    'source_features': '来源站特征贡献',
    'city_entries': '城市入口贡献明细',
    'completeness': '完整性检验结果',
}


def range_name(time_range):
    if time_range not in TIME_RANGES:
        raise ValueError(f"未知时间范围 {time_range!r}，请选择 'test' 或 'full'")
    return TIME_RANGES[time_range]


def result_dir(target, *, local, steps=N_STEPS, root=DEFAULT_ROOT, time_range='test'):
    """默认 64 步。试验其他步数时隔离目录，避免覆盖正式结果。"""
    if target not in VARIABLES:
        raise ValueError(f'未知目标变量 {target}，请选择 TN 或 TN_FLUX')
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('积分步数必须为正整数')
    root = Path(root)
    if steps != N_STEPS:
        root = root / f'steps_{steps}'
    return root / range_name(time_range) / ('分站点解释' if local else '全局解释') / VARIABLES[target]


def redraw_dir(folder):
    """仅当测试集目录还没有原始结果时，允许读取上一版未分时间范围的 NPZ。"""
    raw = folder / RAW
    period = folder.parent.parent
    if period.name == TIME_RANGES['test'] and not raw.exists():
        old = period.parent / folder.parent.name / folder.name / RAW
        if old.is_dir():
            print(f'读取旧版测试集 IG 文件 {old}')
            return old
    return raw


def archive_range(data):
    # 旧版只支持测试集，故无 time_range 字段的归档一律按测试集处理。
    return str(data.get('time_range', 'test'))


def archive_dir(path, data, local):
    """新 NPZ 回到同一变量目录，旧版 NPZ 在旁边按解释范围和变量重新分目录。"""
    parent = Path(path).parent
    target, steps = str(data['target']), int(data['n_steps'])
    time_range = archive_range(data)
    label = range_name(time_range)
    if parent.name == RAW:
        folder = parent.parent
        if folder.name != VARIABLES[target]:
            raise ValueError(f'{path} 的变量与所在目录不一致，请检查 NPZ')
        period = folder.parent.parent
        if period.name in TIME_RANGES.values():
            if period.name != label:
                raise ValueError(f'{path} 的时间范围为{label}，与所在目录不一致')
            return folder
        # 旧目录只读，原始结果和旧版表格均不改动。
        return period / label / folder.parent.name / folder.name
    return result_dir(target, local=local, steps=steps, root=parent, time_range=time_range)


def save_table(folder, kind, stem, table):
    dest = folder / TABLE_DIRS[kind]
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / f'{stem}_{kind}.csv', index=False, encoding='utf-8-sig')


# 仅按特征分组，水站静态属性和动态气象水文指标合并为自然因素。
WATER_QUALITY = {'AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur'}
HYDROMET = {'PET', 'RO'}


def feature_group(node_type, index, name, static_dim):
    if node_type == 'city':
        return '人为因素'
    if index < static_dim or name in HYDROMET:
        return '自然因素'
    if name in WATER_QUALITY:
        return '内源'
    raise ValueError(f"新增水站动态特征 {name} 未分组，请在 ig_results.py 中指定类别")


def rank_features(data):
    """先在该特征所属的输入节点和月份上求平均 |IG|，再对全部特征归一化。"""
    rows, points = [], {}
    for node_type in ('water', 'city'):
        names = data[f'{node_type}_features'].tolist()
        values = data[f'{node_type}_value']
        scores = data[f'{node_type}_ig']
        if values.shape != scores.shape or scores.ndim != 3 or scores.shape[2] != len(names):
            raise ValueError(f"{node_type} 的特征值、IG 和列名不匹配")
        if not np.isfinite(scores).all() or not np.isfinite(values).all():
            raise ValueError(f"{node_type} 含缺失值或无穷值")
        for i, name in enumerate(names):
            if name in points:
                raise ValueError(f"特征名重复：{name}")
            group = feature_group(node_type, i, name, int(data['static_dim']))
            x, ig = values[:, :, i].ravel(), scores[:, :, i].ravel()
            points[name] = (x, ig)
            rows.append(dict(feature=name, source='内源' if group == '内源' else '外源',
                             group=group, n_points=len(ig),
                             mean_abs_ig=np.abs(ig).mean(dtype=np.float64)))

    ranking = pd.DataFrame(rows).sort_values('mean_abs_ig', ascending=False, kind='stable')
    total = ranking['mean_abs_ig'].sum()
    if total == 0:
        raise ValueError("所有 IG 均为 0，无法计算相对贡献占比")
    ranking['share_pct'] = ranking['mean_abs_ig'] / total * 100
    ranking.insert(0, 'rank', np.arange(1, len(ranking) + 1))
    return ranking.reset_index(drop=True), points


def swarm_table(data, ranking, points):
    """按图中行序展开每个点，颜色和横坐标共用同一月份、同一个输入位置。"""
    local = 'site' in data
    water_features = set(data['water_features'])
    water = data['source'] if local else np.arange(len(data['water_nm']))
    city = data['city_idx'] if local else np.arange(len(data['city_nm']))
    dates = data['dates']
    rows = []
    for row in ranking.itertuples(index=False):
        is_water = row.feature in water_features
        node = water if is_water else city
        names = data['water_nm'] if is_water else data['city_nm']
        values, signed = points[row.feature]
        frame = pd.DataFrame(dict(
            target=str(data['target']), rank=row.rank, feature=row.feature, group=row.group,
            month=np.repeat(dates, len(node)), node_type='water' if is_water else 'city',
            node_idx=np.tile(node, len(dates)), node_name=np.tile(names[node], len(dates)),
            feature_value=values, signed_ig=signed))
        if local:
            # 同一城市可经多个站点进入河网，保留每条边的来源站及编号。
            src = water if is_water else data['entry']
            frame.insert(1, 'target_comid', data['water_nm'][int(data['site'])])
            frame['source_comid'] = np.tile(data['water_nm'][src], len(dates))
            frame['edge_id'] = '' if is_water else np.tile(data['edge_ids'][data['edge_row']], len(dates))
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


def export_features(folder, data, ranking, points, plot, lang, linear):
    """分开保存两组绘图数据，再按需要生成一张叠加图。"""
    target = str(data['target'])
    comid = data['water_nm'][int(data['site'])] if 'site' in data else None
    stem = target if comid is None else f'{target}_{comid}'
    save_table(folder, 'feature_ranking', stem + '_ig', ranking)
    save_table(folder, 'beeswarm', stem + '_ig', swarm_table(data, ranking, points))
    if plot:
        from src.explain.feature_plots import save_overlay
        save_overlay(folder / OVERLAY, target, ranking, points, comid=comid, lang=lang, linear=linear)


def export_global_results(archive, plot=True, lang='zh', linear=False, *, time_range=None, steps=None):
    """只读取 NPZ，支持免加载权重重新导表和绘图。"""
    with np.load(archive, allow_pickle=False) as raw:
        data = dict(raw)
    if 'site' in data:
        raise ValueError('分站点 NPZ 请使用 local_results.py')
    if time_range is not None and archive_range(data) != time_range:
        raise ValueError(f'{archive} 与所选时间范围不一致')
    if steps is not None and int(data['n_steps']) != steps:
        raise ValueError(f'{archive} 与所选积分步数不一致')
    folder = archive_dir(archive, data, local=False)
    ranking, points = rank_features(data)
    export_features(folder, data, ranking, points, plot, lang, linear)
    check = pd.DataFrame(dict(target=str(data['target']), month=data['dates'],
                              convergence_delta=data['convergence_delta']))
    save_table(folder, 'completeness', str(data['target']), check)
    print(f'全局解释结果已保存至 {folder}')
