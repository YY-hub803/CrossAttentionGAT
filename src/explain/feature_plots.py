"""将全局贡献占比与 IG 蜂群图叠加在同一绘图区，可从 NPZ 单独重绘。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager, patheffects
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


# 仅按特征分组，水站静态属性和动态气象水文指标合并为自然因素。
WATER_QUALITY = {'AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur'}
HYDROMET = {'PET', 'RO'}
GROUPS = {
    '内源': ('内源 · 动态水质', '#345C94', 'o'),
    '自然因素': ('外源 · 自然因素', '#188276', 's'),
    '人为因素': ('外源 · 人为因素', '#C97224', '^'),
}
VALUE_CMAP = LinearSegmentedColormap.from_list('feature_value', ['#0087D9', '#6457B3', '#D90060'])
INK = '#191F26'
CJK_FONTS = ['Microsoft YaHei', 'SimHei', 'PingFang SC', 'Noto Sans CJK SC', 'Noto Sans CJK JP',
             'Source Han Sans SC', 'WenQuanYi Zen Hei', 'SimSun']
AVAILABLE = {f.name for f in font_manager.fontManager.ttflist}
CJK_FONT = next((font for font in CJK_FONTS if font in AVAILABLE), None)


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


def plot_share(ax, ranking, y, zh):
    """背景层。占比从左边界的 0% 开始，数值按顶部横轴读取。"""
    share = ranking['share_pct'].to_numpy()
    ax.barh(y, share, height=0.70, color='#BCE0F8', linewidth=0)
    ax.set_xlim(0, max(16, 2 * np.ceil(share.max() / 2)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('全局特征贡献占比（%）' if zh else 'Global feature importance (%)', labelpad=6)
    ax.spines[['bottom', 'right']].set_visible(False)
    ax.spines['left'].set_color('#B0B8BF')
    ax.set_yticks(y, ranking['feature'])
    ax.tick_params(axis='y', length=0, pad=12, labelsize=8.8)

    # 特征来源用轴外符号表示，避免与蜂群点的连续色标混用。
    for group, (_, color, marker) in GROUPS.items():
        selected = ranking['group'].to_numpy() == group
        ax.scatter(np.full(selected.sum(), -0.018), y[selected], s=12, marker=marker,
                   color=color, linewidths=0, transform=ax.get_yaxis_transform(), clip_on=False)


def plot_swarm(ax, ranking, points, y, linear, zh):
    """前景层。只沿纵向堆叠，所有点按原始有符号 IG 定位。"""
    max_abs = max(float(np.max(np.abs(ig))) for _, ig in points.values())
    limit = max(5.6, max_abs * 1.05)
    if linear:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=12, symmetric=True, integer=True))
        xlabel = '有符号 IG 值' if zh else 'Signed IG value'
    else:
        ax.set_xscale('asinh', linear_width=0.25)
        ticks = np.array([0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50])
        ticks = ticks[ticks <= limit]
        ticks = np.r_[-ticks[::-1], 0, ticks]
        ax.set_xticks(ticks, [f'{v:g}'.replace('-', '−') for v in ticks])
        ax.minorticks_off()
        xlabel = '有符号 IG 值（反双曲正弦刻度）' if zh else 'Signed IG value (asinh scale)'
    ax.set_xlim(-limit, limit)
    ax.xaxis.tick_bottom()
    ax.xaxis.set_label_position('bottom')
    ax.set_xlabel(xlabel, labelpad=6)
    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.axvline(0, color='#797F85', linewidth=0.7, zorder=1)
    transform = ax.xaxis.get_transform().transform

    rng = np.random.default_rng(42)
    for i, name in zip(y, ranking['feature']):
        x, ig = points[name]
        order = rng.permutation(len(ig))
        x, ig = x[order], ig[order]
        offsets = swarm_offsets(0.5 + 0.5 * transform(ig) / transform(limit))
        low, high = np.percentile(x, [5, 95])
        if high == low:
            low, high = x.min(), x.max()
        color = Normalize(low, high, clip=True)(x) if high > low else np.full(len(x), 0.5)
        ax.scatter(ig, i + offsets, c=color, s=1.85, cmap=VALUE_CMAP, vmin=0, vmax=1,
                   alpha=0.70, edgecolors='none', rasterized=True, zorder=2)


def make_figure(ranking, points, target, linear=False, lang='zh'):
    """同一个绘图区、同一组特征行，各层使用独立横轴。"""
    zh = lang == 'zh' and CJK_FONT is not None
    fig = plt.figure(figsize=(180 / 25.4, (42 + 5.9 * len(ranking)) / 25.4))
    share_ax = fig.add_axes([0.20, 0.115, 0.707, 0.802])
    ig_ax = share_ax.twiny()
    ig_ax.patch.set_visible(False)
    ig_ax.set_zorder(share_ax.get_zorder() + 1)
    y = np.arange(len(ranking))
    for ax in (share_ax, ig_ax):
        ax.tick_params(axis='x', labelsize=8.2, length=2.7, width=0.6, pad=3)
        ax.spines['right'].set_visible(False)
    share_ax.set_axisbelow(True)
    share_ax.grid(axis='y', color='#E2E7EB', linewidth=0.38, linestyle=(0, (2, 2)))
    plot_share(share_ax, ranking, y, zh)
    plot_swarm(ig_ax, ranking, points, y, linear, zh)
    share_ax.set_ylim(len(y) - 0.20, -0.80)

    # 模型名置于特征列上方，色标只表示同一特征内的输入值高低。
    share_ax.text(-0.035, 1.038, target, transform=share_ax.transAxes, ha='right',
                  va='bottom', fontsize=10.5, fontweight='bold')
    cax = fig.add_axes([0.937, 0.115, 0.007, 0.802])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=VALUE_CMAP), cax=cax)
    bar.outline.set_visible(False)
    bar.set_ticks([0, 1], labels=['低', '高'] if zh else ['Low', 'High'])
    bar.ax.tick_params(length=0, pad=3, labelsize=8)
    cax.text(4.6, 0.5, '特征值' if zh else 'Feature value', rotation=90,
             ha='center', va='center', transform=cax.transAxes, fontsize=9.3)

    english = ['Internal · Water quality', 'External · Natural', 'External · Human']
    handles = [Line2D([], [], linestyle='none', marker=marker, color=color, markeredgewidth=0,
                      markersize=4.7, label=name if zh else en)
               for (name, color, marker), en in zip(GROUPS.values(), english)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.554, 0.009),
               ncol=3, fontsize=8, frameon=False, handlelength=0.8, columnspacing=2,
               handletextpad=0.45, borderaxespad=0)
    return fig


def export_figures(archive, linear=False, lang='zh'):
    archive = Path(archive)
    with np.load(archive, allow_pickle=False) as data:
        target = str(data['target'])
        ranking, points = rank_features(data)
    folder = archive.parent
    stem = f'{target}_ig_overlay'
    if lang == 'en':
        stem += '_en'
    if linear:
        stem += '_linear'
    ranking.to_csv(folder / f'{target}_ig_feature_ranking.csv', index=False, encoding='utf-8-sig')

    latin = next((f for f in ('Times New Roman', 'Liberation Serif') if f in AVAILABLE), 'DejaVu Serif')
    fonts = [latin, CJK_FONT] if lang == 'zh' and CJK_FONT else [latin]
    with plt.rc_context({'font.family': fonts, 'font.size': 7.5, 'pdf.fonttype': 42,
                         'axes.labelcolor': INK, 'text.color': INK, 'axes.titlecolor': INK,
                         'axes.labelsize': 9.2, 'axes.linewidth': 0.75,
                         'axes.edgecolor': INK, 'savefig.facecolor': 'white'}):
        fig = make_figure(ranking, points, target, linear, lang)
        try:
            fig.savefig(folder / f'{stem}.png', dpi=600)
            # 部分 PDF 阅读器不能正确显示嵌入的 CJK 字体集。仅对中文标签转矢量轮廓，
            # 英文特征名、数值和刻度仍保留为文本，密集散点单独以 600 dpi 栅格化。
            for text in fig.findobj(Text):
                if any('\u4e00' <= c <= '\u9fff' for c in text.get_text()):
                    text.set_path_effects([patheffects.Normal()])
            fig.savefig(folder / f'{stem}.pdf', dpi=600)
        finally:
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="从 NPZ 重绘全局贡献占比与 IG 蜂群叠加图")
    parser.add_argument('archive', type=Path, nargs='+', help='一个或多个模型的 NPZ 文件')
    parser.add_argument('--linear', action='store_true', help='蜂群图改用线性横轴')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh', help='图中文字，默认中文')
    args = parser.parse_args()
    for archive in args.archive:
        export_figures(archive, args.linear, args.lang)
