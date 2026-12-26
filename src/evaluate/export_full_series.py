"""全序列评估与交付导出（2000-01~2023-12，共 288 个月；支持单/多目标）。

唯一保留的全序列脚本（原 src/evaluate/Full_data.py 已合并至此）：
- 前向口径：year_block，每年 12 个月单独冷启动，与 main.py 的 eval_block=12 一致
- 逐目标掩码：loss_unmask_targets 里的目标全部站点参与；其余目标沿用低流量掩码（112 站）
- 输出目录：OutPut/<模型目录>/full_series/
    full_<目标>.csv / full_obs_<目标>.csv       (288 月 × 118 站)
    metrics_by_site.csv / metrics_summary.csv  (all / train / val / test；中位/均值)
    metrics_pooled.csv                          (池化指标补充)
    mean_<目标>.png                             (全站平均序列)
    sites_<目标>/<COMID>.png                    (逐站全序列曲线)
    scatter_<目标>.png                          (逐时段散点 + pooled R²)
    r2_by_site_<目标>.png                       (逐站 R² 分组柱状图)

用法（在项目根目录）：
    python -m src.evaluate.export_full_series
    python src/evaluate/export_full_series.py
    python -m src.evaluate.export_full_series --model_dir <OutPut 下的模型目录名> --stats <train_stats.json 路径>
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import torch

from configs import config as cfg
from src.utils.load_data import load_data, load_siteInfo, load_timeSeries
from src.utils.get_set_loader import HeteroDataset
from src.utils.crit import R2, NSE, KGE, RMSE, MAE
from src.train import test as T_

ap = argparse.ArgumentParser()
ap.add_argument('--model_dir', default=None, help='OutPut 下的模型目录名；默认按配置自动推断')
ap.add_argument('--stats', default=None, help='标准化统计量文件；默认优先模型目录内 train_stats.json')
args = ap.parse_args()

water_nm, city_nm, nc, nw = load_siteInfo(cfg)
dates, T = load_timeSeries(cfg)
d = load_data(cfg, dates, T, nc, nw)
names = list(d['target_names'])

tc = cfg.get('train_config')
dir_model = args.model_dir or ('%s_H%d_%s' % (
    tc['model'], tc['hidden'], tc.get('tag', ''))).rstrip('_')
model_dir = os.path.join(cfg.get('output_dir'), dir_model)
ckpt = os.path.join(model_dir, 'best_model.pt')
if not os.path.exists(ckpt):
    raise FileNotFoundError(f"找不到 {ckpt}，请先运行 python main.py 训练模型")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = T_.load_latest_model(model_dir).to(device).eval()
print('模型目录:', model_dir)
print('目标:', names)

stats_path = args.stats or os.path.join(model_dir, 'train_stats.json')
if not os.path.exists(stats_path):
    stats_path = os.path.join('data', 'dataset', 'train_stats.json')
print('统计量文件:', stats_path)
with open(stats_path, encoding='utf-8') as f:
    raw = json.load(f)
ts = lambda k: torch.as_tensor(raw[k], dtype=torch.float32)

Xn = (d['X'] - ts('x_mean')) / ts('x_std')
Yn = (d['Y'] - ts('y_mean')) / ts('y_std')
Cn = (d['X_city'] - ts('x_city_mean')) / ts('x_city_std')

edge_n = {}
for item in raw.get('edge', {}).values():
    et = tuple(item['edge_type'])
    if et in d['edge_attr']:
        edge_n[et] = (d['edge_attr'][et]
                      - torch.as_tensor(item['mean'], dtype=torch.float32)) \
                     / torch.as_tensor(item['std'], dtype=torch.float32)

ds = HeteroDataset(Xn, Yn, Cn, edge_n, d['edge_index'])

# 逐目标有效站点掩码（优先用 train_stats.json 里记录的 site_mask，否则读 csv）
if 'site_mask' in raw:
    keep_flux = np.asarray(raw['site_mask'], dtype=bool)
else:
    mask_csv = os.path.join(ROOT, 'data', 'dataset', 'site_mask.csv')
    if os.path.exists(mask_csv):
        sm = pd.read_csv(mask_csv, encoding='utf-8-sig')
        mm = {str(a): bool(b) for a, b in zip(sm['site'].astype(str), sm['keep'])}
        keep_flux = np.array([mm.get(str(s), True) for s in water_nm])
    else:
        keep_flux = np.ones(nw, dtype=bool)
UNMASK = set(cfg.get('loss_unmask_targets', []) or [])
keep_var = {nm: (np.ones(nw, bool) if nm in UNMASK else keep_flux.copy()) for nm in names}


class _Yr:
    def __init__(self, base, start, length=12):
        self.base, self.start, self.length = base, start, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.base[self.start + i]


with torch.no_grad():
    outs = [model(_Yr(ds, 12 * k)).cpu().numpy() for k in range(T // 12)]
sim_n = np.concatenate(outs, axis=1)  # [N, 288, F]
obs_n = Yn.numpy()

# 反变换：标准化 log10 空间 -> 物理量纲
ym = np.asarray(raw['y_mean'], dtype=np.float64)
ys = np.asarray(raw['y_std'], dtype=np.float64)
ym = ym.reshape(-1, len(names)) if ym.size else ym.reshape(1, len(names))
ys = ys.reshape(-1, len(names)) if ys.size else ys.reshape(1, len(names))
if ym.shape[0] == 1:
    ym = np.repeat(ym, nw, axis=0)
    ys = np.repeat(ys, nw, axis=0)
eps = float(cfg.get('target_eps', 0.01))
assert sim_n.shape[-1] == len(names), (sim_n.shape, names)
sim_val = sim_n * ys[:, None, :] + ym[:, None, :]
obs_val = obs_n * ys[:, None, :] + ym[:, None, :]
if str(cfg.get('target_transform', 'none')).lower() == 'log10':
    sim_p = 10.0 ** sim_val - eps
    obs_p = 10.0 ** obs_val - eps
else:
    sim_p, obs_p = sim_val, obs_val

test_years = list(cfg.get('test_years') or [2003, 2008, 2013, 2018, 2022])
val_years = list(cfg.get('val_years') or [2005, 2011, 2016])
years_arr = np.array([x.year for x in dates])

periods = {
    'all': np.ones(T, dtype=bool),
    'train': ~np.isin(years_arr, test_years + val_years),
    'val': np.isin(years_arr, val_years),
    'test': np.isin(years_arr, test_years),
}

out_dir = os.path.join(model_dir, 'full_series')
os.makedirs(out_dir, exist_ok=True)
for k, nm in enumerate(names):
    pd.DataFrame(sim_p[:, :, k].T, index=dates, columns=water_nm).to_csv(
        os.path.join(out_dir, f'full_{nm}.csv'), encoding='utf-8-sig')
    pd.DataFrame(obs_p[:, :, k].T, index=dates, columns=water_nm).to_csv(
        os.path.join(out_dir, f'full_obs_{nm}.csv'), encoding='utf-8-sig')

# ---------------- 指标文件 ----------------
rows = []
for k, nm in enumerate(names):
    kv = keep_var[nm]
    for per, pm in periods.items():
        for j, site in enumerate(water_nm):
            o = obs_p[j, pm, k]
            s = sim_p[j, pm, k]
            if not kv[j] or np.nanvar(o) <= 1e-12:
                continue
            kg = KGE(s, o)
            rows.append(dict(var=nm, period=per, site=str(site),
                             n=int(pm.sum()), n_valid=int(np.isfinite(o).sum()), keep=bool(kv[j]),
                             NSE=NSE(s, o), R2=R2(s, o), KGE=kg[0],
                             corr=kg[1], alpha=kg[2], beta=kg[3],
                             RMSE=RMSE(s, o), MAE=MAE(s, o), Bias=float(np.mean(s - o))))
mb = pd.DataFrame(rows)
mb.to_csv(os.path.join(out_dir, 'metrics_by_site.csv'), index=False, encoding='utf-8-sig')
ms = (mb.groupby(['var', 'period'])
        .agg(n_site=('site', 'size'),
             NSE_median=('NSE', 'median'), NSE_mean=('NSE', 'mean'),
             R2_median=('R2', 'median'), R2_mean=('R2', 'mean'),
             KGE_median=('KGE', 'median'), KGE_mean=('KGE', 'mean'),
             RMSE_median=('RMSE', 'median'), RMSE_mean=('RMSE', 'mean'),
             MAE_median=('MAE', 'median'), MAE_mean=('MAE', 'mean'),
             Bias_median=('Bias', 'median'), Bias_mean=('Bias', 'mean'),
             corr_mean=('corr', 'mean'), alpha_mean=('alpha', 'mean'),
             beta_mean=('beta', 'mean'))
        .reset_index())
ms['period'] = pd.Categorical(ms['period'], ['all', 'train', 'val', 'test'], ordered=True)
ms = ms.sort_values(['var', 'period'])
ms.to_csv(os.path.join(out_dir, 'metrics_summary.csv'), index=False, encoding='utf-8-sig')

pool_rows = []
for k, nm in enumerate(names):
    kv = keep_var[nm]
    for per, pm in periods.items():
        o = obs_p[kv][:, pm, k].reshape(-1)
        s = sim_p[kv][:, pm, k].reshape(-1)
        pool_rows.append(dict(var=nm, period=per, n_site=int(kv.sum()), n_points=int(o.size),
                              NSE_pooled=NSE(s, o), R2_pooled=R2(s, o), KGE_pooled=KGE(s, o)[0],
                              RMSE_pooled=RMSE(s, o), MAE_pooled=MAE(s, o)))
mp = pd.DataFrame(pool_rows)
mp.to_csv(os.path.join(out_dir, 'metrics_pooled.csv'), index=False, encoding='utf-8-sig')

print('\n===== 全序列模拟 指标汇总（逐站中位/均值） =====')
show_cols = ['var', 'period', 'n_site', 'R2_mean', 'R2_median', 'NSE_median',
             'KGE_median', 'KGE_mean', 'RMSE_median', 'MAE_median', 'Bias_median']
print(ms[show_cols].round(3).to_string(index=False))
print('\n池化指标:')
print(mp[['var', 'period', 'NSE_pooled', 'KGE_pooled', 'RMSE_pooled']].round(3).to_string(index=False))
print('已保存 metrics_by_site.csv / metrics_summary.csv / metrics_pooled.csv')

plt.style.use('seaborn-v0_8-white')
plt.rcParams['font.family'] = ['Times New Roman', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


def shade(ax, alpha_t=0.14, alpha_v=0.08):
    for y in test_years:
        i = np.where(years_arr == y)[0]
        ax.axvspan(dates[i[0]], dates[i[-1]], color='#c0392b', alpha=alpha_t, lw=0)
    for y in val_years:
        i = np.where(years_arr == y)[0]
        ax.axvspan(dates[i[0]], dates[i[-1]], color='#2e86ab', alpha=alpha_v, lw=0)


UNIT = {'TN': ('TN (mg/L)', 'mg/L'), 'TN_FLUX': ('TN flux (g/s)', 'g/s')}

# ---- 全站平均（逐变量有效站点）----
for k, nm in enumerate(names):
    kv = keep_var[nm]
    o = obs_p[kv, :, k].mean(0)
    s = sim_p[kv, :, k].mean(0)
    sub = mb[(mb['var'] == nm) & (mb['period'] == 'test')]['NSE'].median()
    fig, ax = plt.subplots(figsize=(11, 4))
    shade(ax)
    ax.plot(dates, o, color='k', lw=1.1, ls='--', label='Observed')
    ax.plot(dates, s, color='#c0392b', lw=1.3, label='Simulated')
    ax.set_ylabel(UNIT.get(nm, (nm, nm))[0], fontsize=9)
    ax.set_title(f'{nm} · mean of {int(kv.sum())} sites (2000–2023) · '
                 f'test-period NSE(site median) {sub:.3f}', fontsize=10)
    ax.grid(alpha=.3, ls='--')
    ax.legend(fontsize=8, loc='upper right')
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f'mean_{nm}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'{nm}: 平均序列图 {os.path.join(out_dir, f"mean_{nm}.png")}')

# ---- 逐站 ----
for k, nm in enumerate(names):
    kv = keep_var[nm]
    sub = os.path.join(out_dir, f'sites_{nm}')
    os.makedirs(sub, exist_ok=True)
    te_m = periods['test']
    for j, site in enumerate(water_nm):
        o, s = obs_p[j, :, k], sim_p[j, :, k]
        sst = ((o - o.mean()) ** 2).sum()
        nse_te = 1 - ((o - s)[te_m] ** 2).sum() / sst if sst > 1e-12 else np.nan
        fig, ax = plt.subplots(figsize=(10, 2.9))
        shade(ax)
        ax.plot(dates, o, color='k', lw=0.9, ls='--', label='Observed')
        ax.plot(dates, s, color='#c0392b', lw=1.1, label='Simulated')
        flag = '' if kv[j] else '  [low-flow masked]'
        ax.set_title(f'{nm} · {site}{flag}   test-period NSE {nse_te:.2f}', fontsize=9)
        ax.set_ylabel(UNIT.get(nm, (nm, ''))[1], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=.25, ls='--')
        ax.xaxis.set_major_locator(mdates.YearLocator(3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.legend(fontsize=7, loc='best')
        plt.tight_layout()
        fig.savefig(os.path.join(sub, f'{site}.png'), dpi=110, bbox_inches='tight')
        plt.close(fig)
    print(f'{nm}: {nw} 站图在 {sub}')

# ---- 逐时段散点（按 train/val/test 着色，标注 pooled R²；TN_FLUX 用 log 坐标）----
SCATTER_COLORS = {'train': '#9aa4b2', 'val': '#e0a800', 'test': '#c0392b'}
for k, nm in enumerate(names):
    kv = keep_var[nm]
    logax = (nm == 'TN_FLUX')
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for per in ['train', 'val', 'test']:
        pm_ = periods[per]
        p = sim_p[kv][:, pm_, k].ravel()
        o = obs_p[kv][:, pm_, k].ravel()
        m = np.isfinite(o) & np.isfinite(p)
        if logax:
            m &= (o > 0) & (p > 0)
        ax.scatter(o[m], p[m], s=7, alpha=.45, color=SCATTER_COLORS[per],
                   label=f'{per} · pooled R²={R2(p[m], o[m]):.2f}')
    oo = obs_p[kv][:, :, k]
    lo, hi = np.nanmin(oo), np.nanmax(oo)
    if logax:
        lo = max(1.0, lo)
        ax.set_xscale('log')
        ax.set_yscale('log')
        hi = max(hi, lo * 10)
    ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
    unit_label = UNIT.get(nm, (nm, nm))[0]
    ax.set_xlabel(f'Observed {unit_label}', fontsize=9)
    ax.set_ylabel(f'Simulated {unit_label}', fontsize=9)
    ax.set_title(f'{nm} · all sites pooled', fontsize=11)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=.3, ls='--')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f'scatter_{nm}.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'{nm}: 散点图 scatter_{nm}.png')

# ---- 逐站 R² 分组柱状图（train / val / test）----
PERIOD_LABEL = {'train': '训练段', 'val': '验证段', 'test': '测试段'}
for k, nm in enumerate(names):
    dd = mb[mb['var'] == nm]
    sites_ = list(dict.fromkeys(dd['site']))
    fig, ax = plt.subplots(figsize=(12, 3.8))
    w = .26
    xs = np.arange(len(sites_))
    for i, per in enumerate(['train', 'val', 'test']):
        v = [dd[(dd['site'] == s) & (dd['period'] == per)]['R2'].values for s in sites_]
        v = [a[0] if len(a) else np.nan for a in v]
        ax.bar(xs + (i - 1) * w, v, w, label=PERIOD_LABEL[per])
    ax.axhline(0, color='k', lw=.8)
    ax.set_xticks(xs)
    ax.set_xticklabels(sites_, rotation=60, fontsize=7)
    ax.set_ylabel('R²', fontsize=9)
    ax.set_title(f'{nm} · R² by site and period', fontsize=11)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis='y', alpha=.3, ls='--')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f'r2_by_site_{nm}.png'), dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'{nm}: 逐站 R² 柱状图 r2_by_site_{nm}.png')

print('完成：', out_dir)
