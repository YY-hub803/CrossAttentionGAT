"""为中间报告准备：归因表、典型断面图、指标表。"""
import json, os, sys, copy
import numpy as np, pandas as pd, torch
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT); os.chdir(ROOT)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates

from configs import config as cfg
from src.utils.load_data import load_data, load_siteInfo, load_timeSeries
from src.utils.get_set_loader import HeteroDataset
from src.train import test as T_

OUT = 'F:/Big Paper/AI/中间报告'
FIG = OUT + '/figures'
wn, cn, nc, nw = load_siteInfo(cfg)
dates, T = load_timeSeries(cfg)
d = load_data(cfg, dates, T, nc, nw)
raw = json.load(open('data/dataset/train_stats.json', encoding='utf-8'))
ts = lambda k: torch.as_tensor(raw[k], dtype=torch.float32)
Xs = d['edge_attr']

Xn = (d['X'] - ts('x_mean')) / ts('x_std')
Yn = (d['Y'] - ts('y_mean')) / ts('y_std')
Cn = (d['X_city'] - ts('x_city_mean')) / ts('x_city_std')
edge_n = {}
for item in raw.get('edge', {}).values():
    et = tuple(item['edge_type'])
    if et in d['edge_attr']:
        edge_n[et] = (d['edge_attr'][et] - torch.as_tensor(item['mean'], dtype=torch.float32)) / torch.as_tensor(item['std'], dtype=torch.float32)

tag = 'dual_pruned_ea_yearblock_sitecal_tnall_disnew'
mdir = f'OutPut/GruEAHGTModel_B8_H64_L12_NL1_NH2_lr0.0010_{tag}'
model = T_.load_latest_model(mdir).to('cuda').eval()
names = d['target_names']; assert names == ['TN', 'TN_FLUX']
test_years = [2003, 2008, 2013, 2018, 2022]; val_years = [2005, 2011, 2016]
yrs = np.array([x.year for x in dates])
test_idx = np.where(np.isin(yrs, test_years))[0]
sm = pd.read_csv('data/dataset/site_mask.csv', encoding='utf-8-sig')
mm = {str(a): bool(b) for a, b in zip(sm['site'].astype(str), sm['keep'])}
keep_flux = np.array([mm[str(s)] for s in wn]); keep_tn = np.ones(len(wn), bool)

# 构造 60 个测试月的张量（按年顺序，每年 12 个月连续）
Xw_t = torch.stack([Xn[:, i, :] for i in test_idx], dim=1).to('cuda')
Xc_t = torch.stack([Cn[:, i, :] for i in test_idx], dim=1).to('cuda')

class Blk:
    def __init__(self, base, s, n=12): self.base, self.s, self.n = base, s, n
    def __len__(self): return self.n
    def __getitem__(self, i): return self.base[self.s + i]

ds = HeteroDataset(Xn, Yn, Cn, edge_n, d['edge_index'])

def grad_attr(ch, keep):
    Xw = Xw_t.clone().detach().requires_grad_(True)
    Xc = Xc_t.clone().detach().requires_grad_(True)
    class V:
        def __len__(self): return Xw.shape[1]
        def __getitem__(self, i):
            data = ds[test_idx[i]]
            data['water'].x = Xw[:, i]; data['city'].x_dyn = Xc[:, i]
            return data
    mask = torch.tensor(keep, dtype=torch.float32, device='cuda').view(-1, 1)
    loss = 0.0
    for k in range(5):
        class Vb:
            def __len__(self): return 12
            def __getitem__(self, i):
                data = ds[test_idx[12*k+i]]
                data['water'].x = Xw[:, 12*k+i]; data['city'].x_dyn = Xc[:, 12*k+i]
                return data
        out = model(Vb())[..., ch]
        loss = loss + (out * mask).sum()
    loss.backward()
    aw = (Xw.grad * Xw).abs().mean(dim=(0, 1)).detach().cpu().numpy()
    ac = (Xc.grad * Xc).abs().mean(dim=(0, 1)).detach().cpu().numpy()
    return aw, ac

names_attr = ['ATTR_dis_m3_pmn','ATTR_ele_mt_smn','ATTR_ero_kh_sav','ATTR_lkv_mc_usu','ATTR_pet_mm_syr',
              'ATTR_run_mm_syr','ATTR_sgr_dk_sav','ATTR_soc_th_sav','ATTR_swc_pc_syr']
names_soil = ['SOIL_SAND','SOIL_TOTAL_N','SOIL_REF_BULK']
dyn = ['AN','DO','CODMn','EC','pH','Tur','PET','RO']
city_cols = list((cfg.get('se_x') or {}).keys())
wcols = names_attr + names_soil + dyn
Ai = {n: i for i, n in enumerate(wcols)}
G = {
 '静态-水文/流量': [Ai[x] for x in ['ATTR_dis_m3_pmn','ATTR_lkv_mc_usu','ATTR_run_mm_syr']],
 '静态-土壤（含侵蚀）': [Ai[x] for x in ['ATTR_soc_th_sav','ATTR_swc_pc_syr','SOIL_SAND','SOIL_TOTAL_N','SOIL_REF_BULK','ATTR_ero_kh_sav']],
 '静态-地形': [Ai[x] for x in ['ATTR_ele_mt_smn','ATTR_sgr_dk_sav']],
 '静态-气候（PET）': [Ai[x] for x in ['ATTR_pet_mm_syr']],
 '动态-水质现状': [Ai[x] for x in ['AN','DO','CODMn','EC','pH','Tur']],
 '动态-气象水文': [Ai[x] for x in ['PET','RO']],
 '城市-社会经济（7维）': 'city',
}
res = {}
for ch, keep in [(0, keep_tn), (1, keep_flux)]:
    aw, ac = grad_attr(ch, keep)
    tot = aw.sum() + ac.sum()
    shares = {g: (100*ac.sum()/tot if ids=='city' else 100*aw[ids].sum()/tot) for g, ids in G.items()}
    res[names[ch]] = shares
    if ch == 0:
        per_var = pd.DataFrame({'feature': wcols + city_cols,
                                'share_TN%': list(100*aw/tot) + list(100*ac/tot)})
adf = pd.DataFrame({'category': list(G.keys()), 'TN_share%': [res['TN'][g] for g in G], 'FLUX_share%': [res['TN_FLUX'][g] for g in G]})
adf.loc[len(adf)] = ['合计', adf['TN_share%'].sum(), adf['FLUX_share%'].sum()]
adf.to_csv(os.path.join(OUT, 'attribution_by_category.csv'), index=False, encoding='utf-8-sig')
per_var.to_csv(os.path.join(OUT, 'attribution_by_variable_TN.csv'), index=False, encoding='utf-8-sig')
print(adf.round(1).to_string(index=False))
print('city top vars TN:', per_var[per_var.feature.isin(city_cols)].nlargest(4,'share_TN%')[['feature','share_TN%']].round(2).values.tolist())

# ---------- 归因柱状图 ----------
plt.style.use('seaborn-v0_8-white')
plt.rcParams['font.family'] = ['SimSun','Times New Roman']; plt.rcParams['axes.unicode_minus'] = False
fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=200)
cats = list(G.keys()); y = np.arange(len(cats)); h = 0.38
ax.barh(y + h/2, [res['TN'][c] for c in cats], h, label='TN 浓度', color='#4A5A6A')
ax.barh(y - h/2, [res['TN_FLUX'][c] for c in cats], h, label='TN 通量', color='#2E86AB')
for i, c in enumerate(cats):
    ax.text(res['TN'][c]+0.3, i+h/2, f'{res["TN"][c]:.1f}', va='center', fontsize=7.5)
    ax.text(res['TN_FLUX'][c]+0.3, i-h/2, f'{res["TN_FLUX"][c]:.1f}', va='center', fontsize=7.5)
ax.set_yticks(y); ax.set_yticklabels(cats, fontsize=8.5); ax.invert_yaxis()
ax.set_xlabel('梯度×输入归因占比（%）', fontsize=9); ax.tick_params(labelsize=8)
ax.legend(fontsize=8, loc='lower right'); ax.grid(axis='x', ls='--', alpha=0.3)
plt.tight_layout(); fig.savefig(os.path.join(FIG, 'attribution_bar.png'), bbox_inches='tight'); plt.close(fig)

# ---------- 典型断面选择与图 ----------
F = mdir + '/full_series/'
sd = pd.read_csv(F + 'full_TN.csv', index_col=0, parse_dates=True)
sdF = pd.read_csv(F + 'full_TN_FLUX.csv', index_col=0, parse_dates=True)
od = pd.read_csv(F + 'full_obs_TN.csv', index_col=0, parse_dates=True)
odF = pd.read_csv(F + 'full_obs_TN_FLUX.csv', index_col=0, parse_dates=True)
mbs = pd.read_csv(F + 'metrics_by_site.csv'); mbs['site'] = mbs['site'].astype(str)
mt = mbs[(mbs['period']=='test') & (mbs['var']=='TN')].set_index('site')['NSE']
mf = mbs[(mbs['period']=='test') & (mbs['var']=='TN_FLUX')].set_index('site')['NSE']
common = [s for s in mf.index]
sc = ((mt[common].rank(pct=True) + mf[common].rank(pct=True))/2).sort_values()
sites = [sc.index[int(round(len(sc)*q))] for q in [0.97, 0.72, 0.35, 0.06]]
print('典型断面:', sites)
rows = []
for s in sites:
    rows.append(dict(site=s, TN_NSE=round(float(mt[s]),3), FLUX_NSE=round(float(mf[s]),3)))
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'typical_sites.csv'), index=False, encoding='utf-8-sig')
print(pd.DataFrame(rows).to_string(index=False))

fig, axes = plt.subplots(4, 2, figsize=(11.0, 8.0), dpi=180, sharex=True)
for i, s in enumerate(sites):
    for j, (so, oo, lab, col) in enumerate([(sd, od, 'TN (mg/L)', '#c0392b'), (sdF, odF, 'TN flux (g/s)', '#2E86AB')]):
        ax = axes[i, j]
        ax.axvspan(dates[0], dates[-1], color='w')
        for yr in test_years:
            k = np.where(yrs==yr)[0]; ax.axvspan(dates[k[0]], dates[k[-1]], color='#c0392b', alpha=0.12, lw=0)
        ax.plot(dates, oo[s].values, color='k', lw=0.8, ls='--', label='观测')
        ax.plot(dates, so[s].values, color=col, lw=1.0, label='模拟')
        nse = mt[s] if j==0 else mf[s]
        ax.set_title(f'{s} · {lab} · 测试年 NSE {nse:.2f}', fontsize=8.5)
        ax.tick_params(labelsize=7); ax.grid(alpha=0.25, ls='--')
        ax.xaxis.set_major_locator(mdates.YearLocator(4)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        if i==0 and j==0: ax.legend(fontsize=7, loc='upper right')
plt.tight_layout(); fig.savefig(os.path.join(FIG, 'typical_stations.png'), bbox_inches='tight'); plt.close(fig)
print('fig saved')
