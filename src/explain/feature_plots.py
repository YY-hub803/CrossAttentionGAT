"""将全局贡献占比与 IG 蜂群图绘在共享纵轴的两个面板上，可从 NPZ 单独重绘。"""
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
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


# 仅按特征分组，水站静态属性和动态气象水文指标合并为自然因素。
WATER_QUALITY = {'AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur'}
HYDROMET = {'PET', 'RO'}
GROUPS = {
    '内源': ('内源 · 动态水质', '#356995'),
    '自然因素': ('外源 · 自然因素', '#178475'),
    '人为因素': ('外源 · 人为因素', '#D17A32'),
}
VALUE_CMAP = LinearSegmentedColormap.from_list('feature_value', ['#0079D7', '#8844AB', '#E90057'])
INK = '#1B2C3B'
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


def plot_share(ax, ranking, y):
    """条形与数值列分开排版，两种模型的占比轴均从 0 到 16%，超出时自动扩展。"""
    share = ranking['share_pct'].to_numpy()
    colors = [GROUPS[g][1] for g in ranking['group']]
    ax.barh(y, share, height=0.59, color=colors, linewidth=0)
    ax.set_xlim(0, max(16, 4 * np.ceil(share.max() / 4)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.grid(axis='x', color='#DFE5EA', linewidth=0.45)
    ax.spines['left'].set_visible(True)
    ax.set_yticks(y, ranking['feature'])
    ax.tick_params(axis='y', length=0, pad=4, labelsize=7.4, colors=INK)

    # x 使用面板相对坐标，y 使用左右面板共用的特征下标。
    for i, pct in zip(y, share):
        ax.text(1.275, i, f'{pct:.2f}%', transform=ax.get_yaxis_transform(),
                va='center', ha='right', color=INK, fontsize=7.1)


def plot_swarm(ax, ranking, points, y, linear):
    """每个输入节点、月份各一个点。位置、颜色和特征始终同步。"""
    max_abs = max(float(np.max(np.abs(ig))) for _, ig in points.values())
    limit = max(6, max_abs * 1.06)
    if not linear:
        # 使用相同的刻度展示两种模型，保留所有点并展开零附近的密集区域。
        ax.set_xscale('asinh', linear_width=0.1)
        ticks = np.array([0.1, 0.5, 1, 2, 5, 10, 20, 50])
        ticks = ticks[ticks <= limit]
        ticks = np.r_[-ticks[::-1], 0, ticks]
        ax.set_xticks(ticks, [f'{v:g}'.replace('-', '−') for v in ticks])
        ax.minorticks_off()
    else:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
    ax.set_xlim(-limit, limit)
    ax.tick_params(axis='y', left=False, labelleft=False)
    ax.grid(axis='y', color='#D7DFE5', linewidth=0.46, linestyle=(0, (2, 2.4)))
    ax.axvline(0, color='#7C8994', linewidth=0.8, zorder=1)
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
        ax.scatter(ig, i + offsets, c=color, s=1.05, cmap=VALUE_CMAP, vmin=0, vmax=1,
                   alpha=0.63, edgecolors='none', rasterized=True, zorder=2)


def make_figure(ranking, points, target, linear=False, lang='zh'):
    """按双栏通栏宽 180 mm 排版。只在左边绘制一次特征名。"""
    zh = lang == 'zh' and CJK_FONT is not None
    titles = {'TN': ('总氮浓度', 'TN concentration'), 'TN_FLUX': ('总氮通量', 'TN flux')}
    title = f'{titles[target][0]}（{target}）' if zh else titles[target][1]
    fig, (left, right) = plt.subplots(
        1, 2, sharey=True, figsize=(180 / 25.4, (41 + 5.5 * len(ranking)) / 25.4),
        gridspec_kw={'width_ratios': [1, 2.04], 'wspace': 0.27,
                     'left': 0.173, 'right': 0.927, 'bottom': 0.078, 'top': 0.862})
    y = np.arange(len(ranking))
    for ax in (left, right):
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(axis='x', labelsize=7, colors=INK, width=0.5, length=2.5, pad=3)
    plot_share(left, ranking, y)
    plot_swarm(right, ranking, points, y, linear)
    left.set_ylim(len(y) - 0.45, -0.55)

    left.set_title('(a)  全局特征排序' if zh else '(a)  Global feature ranking',
                   loc='left', fontweight='bold', pad=7)
    right.set_title('(b)  特征贡献分布' if zh else '(b)  Feature attribution distribution',
                    loc='left', fontweight='bold', pad=7)
    left.set_xlabel('特征贡献占比（%）' if zh else 'Contribution share (%)', labelpad=6)
    if zh:
        xlabel = '有符号 IG 值（线性刻度）' if linear else '有符号 IG 值（反双曲正弦刻度）'
    else:
        xlabel = 'Signed IG (linear)' if linear else 'Signed IG (asinh scale)'
    right.set_xlabel(xlabel, labelpad=6)

    # 顶栏只说明模型及条形颜色。点的颜色单独使用连续色标。
    fig.text(0.024, 0.958, title, va='center', fontsize=11, fontweight='bold')
    english = ['Internal · Water quality', 'External · Natural', 'External · Human']
    handles = [Patch(label=name if zh else en, color=color, linewidth=0)
               for (name, color), en in zip(GROUPS.values(), english)]
    fig.legend(handles=handles, loc='center right', bbox_to_anchor=(0.978, 0.958),
               ncol=3, fontsize=7.5, frameon=False, handlelength=1.35, handleheight=0.87,
               handletextpad=0.55, columnspacing=1.8, borderaxespad=0)
    fig.add_artist(Line2D([0.024, 0.976], [0.924, 0.924], transform=fig.transFigure,
                          color='#B8C3CC', linewidth=0.6))

    cax = fig.add_axes([0.949, 0.303, 0.009, 0.334])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap=VALUE_CMAP), cax=cax)
    bar.outline.set_visible(False)
    bar.set_ticks([])
    cax.text(0.5, 1.032, '高' if zh else 'High', transform=cax.transAxes, ha='center', va='bottom')
    cax.text(0.5, -0.032, '低' if zh else 'Low', transform=cax.transAxes, ha='center', va='top')
    bar.set_label('特征值' if zh else 'Feature value', labelpad=3, fontsize=7.5)
    return fig


def export_figures(archive, linear=False, lang='zh'):
    archive = Path(archive)
    with np.load(archive, allow_pickle=False) as data:
        target = str(data['target'])
        ranking, points = rank_features(data)
    folder = archive.parent
    stem = f'{target}_ig_summary'
    if lang == 'en':
        stem += '_en'
    if linear:
        stem += '_linear'
    ranking.to_csv(folder / f'{target}_ig_feature_ranking.csv', index=False, encoding='utf-8-sig')

    latin = next((f for f in ('Arial', 'Liberation Sans') if f in AVAILABLE), 'DejaVu Sans')
    fonts = [latin, CJK_FONT] if lang == 'zh' and CJK_FONT else [latin]
    with plt.rc_context({'font.family': fonts, 'font.size': 7.5, 'pdf.fonttype': 42,
                         'axes.labelcolor': INK, 'text.color': INK, 'axes.titlecolor': INK,
                         'axes.labelsize': 8.3, 'axes.titlesize': 9, 'axes.linewidth': 0.55,
                         'axes.edgecolor': '#8997A4', 'savefig.facecolor': 'white'}):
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
    parser = argparse.ArgumentParser(description="从 NPZ 重绘全局贡献占比与 IG 蜂群组合图")
    parser.add_argument('archive', type=Path, nargs='+', help='一个或多个模型的 NPZ 文件')
    parser.add_argument('--linear', action='store_true', help='蜂群图改用线性横轴')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh', help='图中文字，默认中文')
    args = parser.parse_args()
    for archive in args.archive:
        export_figures(archive, args.linear, args.lang)
