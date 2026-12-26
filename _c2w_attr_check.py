"""C2WGATModel 归因检查：梯度×输入 vs 严格 IG（零基线）的各类占比。

同时导出城市->站点注意力 alpha 与逐边偏置，确认城市信息通道强度。
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from configs import config as cfg  # noqa: E402
from src.models.c2w_gat import EDGE_CITY_WATER, EDGE_WATER  # noqa: E402
from src.train import test as T_  # noqa: E402
from src.utils.get_set_loader import HeteroDataset  # noqa: E402
from src.utils.load_data import load_data, load_siteInfo, load_timeSeries  # noqa: E402

wn, cn, nc, nw = load_siteInfo(cfg)
dates, T = load_timeSeries(cfg)
d = load_data(cfg, dates, T, nc, nw)
raw = json.load(open('data/dataset/train_stats.json', encoding='utf-8'))
ts = lambda k: torch.as_tensor(raw[k], dtype=torch.float32)

Xn = (d['X'] - ts('x_mean')) / ts('x_std')
Yn = (d['Y'] - ts('y_mean')) / ts('y_std')
Cn = (d['X_city'] - ts('x_city_mean')) / ts('x_city_std')
edge_n = {}
for item in raw.get('edge', {}).values():
    et = tuple(item['edge_type'])
    if et in d['edge_attr']:
        edge_n[et] = (d['edge_attr'][et] - torch.as_tensor(item['mean'], dtype=torch.float32)) \
            / torch.as_tensor(item['std'], dtype=torch.float32)

model_dir = cfg.get('output_dir') + '/' + '%s_H%d_%s' % (
    cfg.get('train_config')['model'],cfg.get('train_config')['hidden'],
    cfg.get('train_config').get('tag', ''))
model = T_.load_latest_model(model_dir).to('cuda').eval()
print('模型:', model_dir)

test_years = [2003, 2008, 2013, 2018, 2022]
yrs = np.array([x.year for x in dates])
test_idx = np.where(np.isin(yrs, test_years))[0]
sm = pd.read_csv('data/dataset/site_mask.csv', encoding='utf-8-sig')
mm = {str(a): bool(b) for a, b in zip(sm['site'].astype(str), sm['keep'])}
keep_flux = np.array([mm[str(s)] for s in wn])
keep_tn = np.ones(len(wn), bool)

ds = HeteroDataset(Xn, Yn, Cn, edge_n, d['edge_index'])
Xw_t = torch.stack([Xn[:, i, :] for i in test_idx], dim=1).to('cuda')   # [N,60,20]
Xc_t = torch.stack([Cn[:, i, :] for i in test_idx], dim=1).to('cuda')   # [Nc,60,7]
names = list(d['target_names'])
assert names == ['TN', 'TN_FLUX']


class _Seq:
    def __init__(self, X, C, start, length=12):
        self.X, self.C, self.start, self.length = X, C, start, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        data = ds[test_idx[self.start + i]]
        data['water'].x = self.X[:, self.start + i]
        data['city'].x_dyn = self.C[:, self.start + i]
        return data


def grad_x_input(ch, keep):
    """旧报告同口径：梯度×输入绝对值平均（各输出 masked sum 后一次反传）。"""
    X = Xw_t.clone().detach().requires_grad_(True)
    C = Xc_t.clone().detach().requires_grad_(True)
    mask = torch.tensor(keep, dtype=torch.float32, device='cuda').view(-1, 1)
    loss = 0.0
    for k in range(5):
        out = model(_Seq(X, C, 12 * k))[..., ch]
        loss = loss + (out * mask).sum()
    loss.backward()
    aw = (X.grad * X).abs().mean(dim=(0, 1)).detach().cpu().numpy()
    ac = (C.grad * C).abs().mean(dim=(0, 1)).detach().cpu().numpy()
    return aw, ac


def ig_share(ch, keep, steps=32):
    """严格积分梯度（零基线=训练均值），标量 F=测试期 masked 输出总和。"""
    mask = torch.tensor(keep, dtype=torch.float32, device='cuda').view(-1, 1)
    g_w = torch.zeros_like(Xw_t)
    g_c = torch.zeros_like(Xc_t)
    for i in range(steps):
        a = (i + 0.5) / steps
        X = (a * Xw_t).detach().requires_grad_(True)
        C = (a * Xc_t).detach().requires_grad_(True)
        loss = 0.0
        for k in range(5):
            out = model(_Seq(X, C, 12 * k))[..., ch]
            loss = loss + (out * mask).sum()
        loss.backward()
        g_w += X.grad.detach()
        g_c += C.grad.detach()
    ig_w = (Xw_t * (g_w / steps)).abs().mean(dim=(0, 1)).detach().cpu().numpy()   # [20]
    ig_c = (Xc_t * (g_c / steps)).abs().mean(dim=(0, 1)).detach().cpu().numpy()   # [7]
    return ig_w, ig_c


names_attr = ['ATTR_dis_m3_pmn', 'ATTR_ele_mt_smn', 'ATTR_ero_kh_sav', 'ATTR_lkv_mc_usu',
              'ATTR_pet_mm_syr', 'ATTR_run_mm_syr', 'ATTR_sgr_dk_sav', 'ATTR_soc_th_sav',
              'ATTR_swc_pc_syr']
names_soil = ['SOIL_SAND', 'SOIL_TOTAL_N', 'SOIL_REF_BULK']
dyn = ['AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur', 'PET', 'RO']
wcols = names_attr + names_soil + dyn
Ai = {n: i for i, n in enumerate(wcols)}
G = {
    '静态-水文/流量': [Ai[x] for x in ['ATTR_dis_m3_pmn', 'ATTR_lkv_mc_usu', 'ATTR_run_mm_syr']],
    '静态-土壤（含侵蚀）': [Ai[x] for x in ['ATTR_soc_th_sav', 'ATTR_swc_pc_syr', 'SOIL_SAND',
                                   'SOIL_TOTAL_N', 'SOIL_REF_BULK', 'ATTR_ero_kh_sav']],
    '静态-地形': [Ai[x] for x in ['ATTR_ele_mt_smn', 'ATTR_sgr_dk_sav']],
    '静态-气候（PET）': [Ai[x] for x in ['ATTR_pet_mm_syr']],
    '动态-水质现状': [Ai[x] for x in ['AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur']],
    '动态-气象水文': [Ai[x] for x in ['PET', 'RO']],
    '城市-社会经济（7维）': 'city',
}

rows = []
for ch, keep in [(0, keep_tn), (1, keep_flux)]:
    aw, ac = grad_x_input(ch, keep)
    tot = aw.sum() + ac.sum()
    sh_g = {g: (100 * ac.sum() / tot if ids == 'city' else 100 * aw[ids].sum() / tot)
            for g, ids in G.items()}
    igw, igc = ig_share(ch, keep)
    tot2 = igw.sum() + igc.sum()
    sh_ig = {g: (100 * igc.sum() / tot2 if ids == 'city' else 100 * igw[ids].sum() / tot2)
             for g, ids in G.items()}
    print(f'\n===== {names[ch]} =====')
    df = pd.DataFrame({'category': list(G.keys()),
                       'grad_x_input_%': [sh_g[g] for g in G],
                       'IG_%': [sh_ig[g] for g in G]})
    df.loc[len(df)] = ['合计', df['grad_x_input_%'].sum(), df['IG_%'].sum()]
    print(df.round(2).to_string(index=False))
    rows.append(df.assign(var=names[ch]))

out = pd.concat(rows, ignore_index=True)
out.to_csv(os.path.join(model_dir, 'attr_share_IG_vs_gxinput.csv'), index=False, encoding='utf-8-sig')

# ---------- alpha / 边偏置统计 ----------
for k in range(5):
    pass
import pandas as pd  # noqa

e_c2w = d['edge_index'][EDGE_CITY_WATER].cpu().numpy()
alpha_rows = []
with torch.no_grad():
    for k in range(5):
        # 用 _Seq 直接取 alpha：return_attention 返回 [12,E]
        _, al = model(_Seq(Xw_t, Xc_t, 12 * k), return_attention=True)
        for t in range(12):
            alpha_rows.append(al[t])
al_arr = np.asarray(alpha_rows)                # [60, E]
einfo = pd.DataFrame({'src_city_idx': e_c2w[0], 'dst_water_idx': e_c2w[1],
                      'city': [str(cn[i]) for i in e_c2w[0]],
                      'station': [str(wn[j]) for j in e_c2w[1]],
                      'alpha_mean_test': al_arr.mean(0), 'alpha_std_test': al_arr.std(0),
                      'edge_bias': model.c2w_attn.edge_bias.detach().cpu().numpy()})
einfo.to_csv(os.path.join(model_dir, 'city2water_attention_test.csv'), index=False,
             encoding='utf-8-sig')
src_cnt = pd.Series(e_c2w[0]).value_counts().reindex(range(nc), fill_value=0)
print('\n城市入射边数分布（城市侧）:')
print('有边城市数', int((src_cnt > 0).sum()), '/', nc)
print('每个站点入射城市数 min/median/max:', pd.Series(e_c2w[1]).value_counts().min(),
      pd.Series(e_c2w[1]).value_counts().median(), pd.Series(e_c2w[1]).value_counts().max())
print('alpha 均值分位:', np.round(np.percentile(al_arr.mean(0), [0, 10, 50, 90, 100]), 3))
print('edge_bias 范围:', round(float(model.c2w_attn.edge_bias.min()), 3),
      round(float(model.c2w_attn.edge_bias.max()), 3))
