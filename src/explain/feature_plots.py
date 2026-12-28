"""全局和分站点共用的叠加图。排名、点数据及站点汇总由结果模块生成。"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.text import Text
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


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


def plot_swarm(ax, ranking, points, y, linear, zh, local=False):
    """前景层。只沿纵向堆叠，所有点按原始有符号 IG 定位。"""
    max_abs = max(float(np.max(np.abs(ig))) for _, ig in points.values())
    limit = max_abs * 1.09 if local else max(5.6, max_abs * 1.05)
    if linear:
        ax.xaxis.set_major_locator(MaxNLocator(nbins=9 if local else 12, symmetric=True, integer=not local))
        xlabel = '有符号 IG 值' if zh else 'Signed IG value'
    else:
        # 单站 IG 数值范围较小，按当前站点自适应，刻度仍显示原始 IG 值。
        width = 10.0 ** np.floor(np.log10(limit)) / 10 if local else 0.25
        ax.set_xscale('asinh', linear_width=width)
        ticks = (width * np.array([1, 3, 10, 30, 100]) if local
                 else np.array([0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 50]))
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
        size = (5.0 if len(ig) <= 180 else 3.1) if local else 1.85
        ax.scatter(ig, i + offsets, c=color, s=size, cmap=VALUE_CMAP, vmin=0, vmax=1,
                   alpha=0.70, edgecolors='none', rasterized=True, zorder=2)


def make_figure(ranking, points, target, linear=False, lang='zh', comid=None):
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
    if comid is not None:
        label = '特征贡献占比（%）' if zh else 'Feature contribution (%)'
        share_ax.set_xlabel(f'COMID {comid}   ·   {label}', labelpad=6)
    plot_swarm(ig_ax, ranking, points, y, linear, zh, local=comid is not None)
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


def save_overlay(folder, target, ranking, points, *, comid=None, lang='zh', linear=False):
    """全局与单站各输出一张叠加图，同时保存为 PNG、PDF。"""
    folder.mkdir(parents=True, exist_ok=True)
    stem = f'{target}_ig_overlay' if comid is None else f'{target}_{comid}_ig_overlay'
    if lang == 'en':
        stem += '_en'
    if linear:
        stem += '_linear'

    latin = next((f for f in ('Times New Roman', 'Liberation Serif') if f in AVAILABLE), 'DejaVu Serif')
    fonts = [latin, CJK_FONT] if lang == 'zh' and CJK_FONT else [latin]
    with plt.rc_context({'font.family': fonts, 'font.size': 7.5, 'pdf.fonttype': 42,
                         'axes.labelcolor': INK, 'text.color': INK, 'axes.titlecolor': INK,
                         'axes.labelsize': 9.2, 'axes.linewidth': 0.75,
                         'axes.edgecolor': INK, 'savefig.facecolor': 'white'}):
        fig = make_figure(ranking, points, target, linear, lang, comid)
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


def export_figures(archive, linear=False, lang='zh'):
    """兼容旧版从全局 NPZ 重绘的调用。"""
    from src.explain.ig_results import export_global_results
    export_global_results(archive, linear=linear, lang=lang)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="从 NPZ 重绘全局贡献占比与 IG 蜂群叠加图")
    parser.add_argument('archive', type=Path, nargs='+', help='一个或多个模型的 NPZ 文件')
    parser.add_argument('--linear', action='store_true', help='蜂群图改用线性横轴')
    parser.add_argument('--lang', choices=['zh', 'en'], default='zh', help='图中文字，默认中文')
    args = parser.parse_args()
    for archive in args.archive:
        export_figures(archive, args.linear, args.lang)
