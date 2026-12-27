"""使用同一批有符号 IG 计算全局排名并绘制蜂群图，可单独读取 NPZ 重绘。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch


# 仅按特征分组，水站静态属性和动态气象水文指标合并为自然因素。
WATER_QUALITY = {'AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur'}
HYDROMET = {'PET', 'RO'}
GROUPS = {
    '内源': ('内源 · 动态水质', '#2661A2'),
    '自然因素': ('外源 · 自然因素', '#148373'),
    '人为因素': ('外源 · 人为因素', '#CD632B'),
}
VALUE_CMAP = LinearSegmentedColormap.from_list('feature_value', ['#0079D7', '#8844AB', '#E90057'])
INK = '#162E43'
CJK_FONTS = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK SC', 'Noto Sans CJK JP',
             'Source Han Sans SC', 'WenQuanYi Zen Hei', 'SimSun']
AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
CJK_FONT = next((font for font in CJK_FONTS if font in AVAILABLE), None)


def label(zh, en):
    # 没有中文字体的服务器也能直接出图。
    return zh if CJK_FONT else en


def feature_group(node_type, index, name, static_dim):
    if node_type == 'city':
        return '人为因素'
    if index < static_dim or name in HYDROMET:
        return '自然因素'
    if name in WATER_QUALITY:
        return '内源'
    raise ValueError(f"新增水站动态特征 {name} 未分组，请在 feature_plots.py 中指定类别")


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


def swarm_offsets(x):
    """在显示坐标上分箱、沿纵轴对称堆叠。横坐标和特征值保持原样。"""
    bins = np.floor(x * 180).astype(int)
    order = np.argsort(bins, kind='stable')
    _, starts, counts = np.unique(bins[order], return_index=True, return_counts=True)
    positions = np.arange(len(x)) - np.repeat(starts, counts)
    centered = positions - (np.repeat(counts, counts) - 1) / 2
    # 平方根缩放让稀疏区的点仍然可见。最密处也限制在本特征一行内。
    offsets = np.empty(len(x))
    offsets[order] = 0.72 * centered / np.sqrt(np.repeat(counts, counts) * counts.max())
    return offsets


def make_axes(ranking, title, subtitle, swarm=False):
    fig = plt.figure(figsize=(9.4, 0.335 * len(ranking) + 2.45))
    ax = fig.add_axes([0.247, 0.086, 0.654 if swarm else 0.704, 0.775])
    fig.text(0.053, 0.952, title, color=INK, fontsize=18, weight='bold')
    fig.text(0.053, 0.918, subtitle, color='#496174', fontsize=10.5)
    english = ['Internal · Water quality', 'External · Natural', 'External · Human']
    handles = [Patch(label=label(zh, en), color=color)
               for (zh, color), en in zip(GROUPS.values(), english)]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.047, 0.9), frameon=False,
               ncol=3, handlelength=1.15, handleheight=0.95, fontsize=10.2, borderaxespad=0)

    y = np.arange(len(ranking))
    ax.set_ylim(len(y) - 0.45, -0.55)
    ax.set_yticks(y, ranking['feature'], fontsize=10.2)
    ax.tick_params(axis='y', length=0, pad=12)
    ax.tick_params(axis='x', colors='#496174', length=0, pad=7, labelsize=9.8)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    colors = [GROUPS[g][1] for g in ranking['group']]
    if swarm:
        # 特征分组独立于点的颜色，后者只表示输入值高低。
        ax.scatter(np.full(len(y), -0.011), y, c=colors, s=22, marker='s',
                   transform=ax.get_yaxis_transform(), clip_on=False, linewidths=0)
    return fig, ax, colors


def plot_ranking(ranking, target, caption, path):
    title = label('全局特征贡献排序', 'Global feature importance')
    fig, ax, colors = make_axes(ranking, f'{target}  ·  {title}', caption)
    share = ranking['share_pct'].to_numpy()
    ax.barh(ranking.index, share, height=0.64, color=colors)
    ax.set_xlim(0, share.max() * 1.16)
    ax.grid(axis='x', color='#E3EAF0', linewidth=0.7)
    for i, pct in enumerate(share):
        ax.annotate(f'{pct:.2f}%', (pct, i), xytext=(5, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9.5)
    ax.set_xlabel(label('特征贡献占比（%）', 'Share of mean absolute IG (%)'), labelpad=10)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_beeswarm(ranking, points, target, path, linear=False):
    title = label('IG 特征贡献蜂群图', 'IG feature beeswarm')
    subtitle = label('每个点对应一个输入节点在一个测试月的贡献，颜色表示该特征的相对取值。',
                     'Each point is one input node in one test month. Color shows relative feature value.')
    fig, ax, _ = make_axes(ranking, f'{target}  ·  {title}', subtitle, swarm=True)
    limit = max(float(np.max(np.abs(ig))) for _, ig in points.values()) * 1.06
    # 极少数大贡献会挤压零点附近的分布。两种刻度均展示完整范围，不截断 IG。
    if not linear:
        ax.set_xscale('asinh', linear_width=0.1)
        ticks = np.array([0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32])
        ticks = ticks[ticks <= limit]
        if len(ticks):
            ticks = np.r_[-ticks[::-1], 0, ticks]
            ax.set_xticks(ticks, [f'{v:g}' for v in ticks])
        ax.minorticks_off()
    ax.set_xlim(-limit, limit)
    transform = ax.xaxis.get_transform().transform
    ax.axvline(0, color='#8294A2', linewidth=1, zorder=1)
    ax.grid(axis='y', color='#DCE5EC', linestyle='--', linewidth=0.7)

    rng = np.random.default_rng(42)
    for row in ranking.itertuples():
        x, ig = points[row.feature]
        # 同一排列作用于特征值和 IG，避免绘制顺序偏向某一站点或月份。
        order = rng.permutation(len(ig))
        x, ig = x[order], ig[order]
        offsets = swarm_offsets(0.5 + 0.5 * transform(ig) / transform(limit))
        low, high = np.percentile(x, [5, 95])
        if high == low:
            low, high = x.min(), x.max()
        color = Normalize(low, high, clip=True)(x) if high > low else np.full(len(x), 0.5)
        ax.scatter(ig, row.Index + offsets, c=color, s=4, cmap=VALUE_CMAP, vmin=0, vmax=1,
                   alpha=0.65, edgecolors='none', rasterized=True, zorder=2)

    scale = label('线性刻度', 'linear') if linear else label('反双曲正弦刻度', 'asinh scale')
    ax.set_xlabel(label(f'有符号 IG 贡献值（{scale}）', f'Signed IG ({scale})'), labelpad=10)
    cax = fig.add_axes([0.933, 0.258, 0.011, 0.438])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=VALUE_CMAP), cax=cax)
    bar.outline.set_visible(False)
    bar.set_ticks([0, 1], labels=label(['低', '高'], ['Low', 'High']))
    bar.ax.tick_params(length=0, pad=4, colors=INK)
    bar.set_label(label('特征值', 'Feature value'), labelpad=-5)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def export_figures(archive, linear=False):
    archive = Path(archive)
    with np.load(archive, allow_pickle=False) as data:
        target = str(data['target'])
        ranking, points = rank_features(data)
        months, sites = len(data['dates']), len(data['valid_indices'])
        caption = label(f'{months} 个测试月   ·   {sites} 个有效输出站点   ·   按各特征的平均绝对 IG 归一化',
                        f'{months} test months   ·   {sites} output sites   ·   Normalized mean absolute IG')
    folder = archive.parent
    ranking.to_csv(folder / f'{target}_ig_feature_ranking.csv', index=False, encoding='utf-8-sig')
    fonts = ['DejaVu Sans', CJK_FONT] if CJK_FONT else ['DejaVu Sans']
    with plt.rc_context({'font.family': fonts, 'axes.unicode_minus': False,
                         'axes.labelcolor': INK, 'text.color': INK, 'axes.labelsize': 11}):
        plot_ranking(ranking, target, caption, folder / f'{target}_ig_feature_ranking.png')
        plot_beeswarm(ranking, points, target, folder / f'{target}_ig_beeswarm.png', linear)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="从 NPZ 重绘 IG 排名图和蜂群图，无需重新计算积分")
    parser.add_argument('archive', type=Path)
    parser.add_argument('--linear', action='store_true', help='改用线性横轴')
    args = parser.parse_args()
    export_figures(args.archive, args.linear)
