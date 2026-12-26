"""C2WGATModel（瞬时版，单目标 TN_FLUX）测试期 IG 归因：全局 + 逐站点。

方法：
  - 积分梯度 IG（零基线 = 标准化空间 0，即训练段均值），α 路径中点法 32 步；
  - 测试期 60 个月（2003/2008/2013/2018/2022），输出站点为通量有效站点 112 个；
  - 对每个输出站点 i 的 F_i = Σ_t y_i(t) 反传（批量 VJP：一次得到 112 个站点的梯度），
    全局归因 F = Σ_{i∈有效站点} F_i = Σ_t Σ_i y_i(t)，由逐站点梯度求和得到；
  - 变量/大类重要性：|IG| = | x · ∫ ∂F/∂x dα |，按输入坐标（水节点 20 维、城市 7 维）汇总。

输出（<模型目录>/IG_attribution/）：
  global_category_IG.csv / global_variable_IG.csv / global_scope_IG.csv
  per_site_category_IG.csv / per_site_category_IG_long.csv
  per_site_variable_IG.csv / per_site_scope_IG.csv
  global_category_IG.png / global_variable_IG.png / per_site_category_heatmap.png
  IG_summary.json
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from configs import config as cfg  # noqa: E402
from src.utils.load_data import load_data, load_siteInfo, load_timeSeries  # noqa: E402
from src.train import test as T_  # noqa: E402

EDGE_CITY_WATER = ('city', 'impact', 'water')
EDGE_WATER = ('water', 'flows_to', 'water')

WATER_CATS = [
    ('static_hydro', '静态-水文/流量', ['ATTR_dis_m3_pmn', 'ATTR_lkv_mc_usu', 'ATTR_run_mm_syr']),
    ('static_soil', '静态-土壤（含侵蚀）',
     ['ATTR_soc_th_sav', 'ATTR_swc_pc_syr', 'SOIL_SAND', 'SOIL_TOTAL_N', 'SOIL_REF_BULK',
      'ATTR_ero_kh_sav']),
    ('static_terrain', '静态-地形', ['ATTR_ele_mt_smn', 'ATTR_sgr_dk_sav']),
    ('static_climate', '静态-气候（PET）', ['ATTR_pet_mm_syr']),
    ('dyn_wq', '动态-水质现状', ['AN', 'DO', 'CODMn', 'EC', 'pH', 'Tur']),
    ('dyn_met', '动态-气象水文', ['PET', 'RO']),
]


class FrameDS:
    """轻量按月帧数据集（模型需要的字段：water.x / city.x_dyn / 两种 edge_index）。"""

    def __init__(self, X, C, edge_index):
        self.X, self.C = X, C
        self.n = X.shape[1]
        self.w_edge = SimpleNamespace(edge_index=edge_index[EDGE_WATER])
        self.c_edge = SimpleNamespace(edge_index=edge_index[EDGE_CITY_WATER])

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return {'water': SimpleNamespace(x=self.X[:, i]),
                'city': SimpleNamespace(x_dyn=self.C[:, i]),
                EDGE_CITY_WATER: self.c_edge,
                EDGE_WATER: self.w_edge}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=32, help='IG 积分步数（中点法）')
    ap.add_argument('--tag', type=str, default='IG_attribution')
    args = ap.parse_args()
    S = args.steps

    t_all = time.time()
    wn, city_nm, nc, nw = load_siteInfo(cfg)
    dates, T = load_timeSeries(cfg)
    d = load_data(cfg, dates, T, nc, nw)
    names = list(d['target_names'])
    assert len(names) == 1 and names[0] in ('TN', 'TN_FLUX'), \
        f'本脚本针对单目标 TN 或 TN_FLUX，当前为 {names}'
    tgt = names[0]
    Fw = d['X'].shape[-1]
    Fc = d['X_city'].shape[-1]

    tc = cfg.get('train_config')
    model_dir = os.path.join(cfg.get('output_dir'),
                             '%s_H%d_%s' % (
                                 tc['model'], tc['hidden'], tc.get('tag', '')))
    model = T_.load_latest_model(model_dir).to('cuda').eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print('模型目录:', model_dir)
    print('参数量:', sum(p.numel() for p in model.parameters()))
    out_dir = os.path.join(model_dir, args.tag)
    os.makedirs(out_dir, exist_ok=True)

    stats_path = os.path.join(model_dir, 'train_stats.json')
    if not os.path.exists(stats_path):
        stats_path = os.path.join('data', 'dataset', 'train_stats.json')
    with open(stats_path, encoding='utf-8') as f:
        raw = json.load(f)
    ts = lambda k: torch.as_tensor(raw[k], dtype=torch.float32)
    Xn = (d['X'] - ts('x_mean')) / ts('x_std')
    Cn = (d['X_city'] - ts('x_city_mean')) / ts('x_city_std')
    edge_index = {k: v.to('cuda') for k, v in d['edge_index'].items()}

    # 特征名（与 load_water_data 的拼接顺序一致：attr -> soil -> 动态）
    attr_cols = [str(c) for c in pd.read_csv(cfg.get('ws_x')['attr']).columns]
    soil_cols = [str(c) for c in pd.read_csv(cfg.get('ws_x')['soil']).columns]
    dyn_cols = list(cfg.get('wq_x').keys())
    water_vars = attr_cols + soil_cols + dyn_cols
    city_vars = list(cfg.get('se_x').keys())
    assert len(water_vars) == Fw == 20, (water_vars, Fw)
    assert len(city_vars) == Fc == 7, (city_vars, Fc)

    # 大类映射
    cat_codes, cat_labels, var_cat = [], [], {}
    for code, label, cols in WATER_CATS:
        cat_codes.append(code)
        cat_labels.append(label)
        for c in cols:
            assert c in water_vars, f'特征名 {c} 不在输入列 {water_vars} 中'
            var_cat[c] = code
    assert all(v in var_cat for v in water_vars), '存在未归类的变量'
    cat_codes.append('city_socio')
    cat_labels.append('城市-社会经济（7 维）')
    for c in city_vars:
        var_cat[c] = 'city_socio'
    w_idx_cat = {code: [water_vars.index(c) for c in cols] for code, _, cols in WATER_CATS}
    c_idx_cat = list(range(Fc))

    # 测试期
    years = np.array([x.year for x in dates])
    test_years = list(cfg.get('test_years') or [2003, 2008, 2013, 2018, 2022])
    te = np.where(np.isin(years, test_years))[0]
    Tn = len(te)
    assert Tn == 60, Tn
    Xw = Xn[:, te, :].to('cuda')          # [N,60,20]
    Cc = Cn[:, te, :].to('cuda')          # [Nc,60,7]
    assert Xw.shape == (nw, Tn, Fw) and Cc.shape == (nc, Tn, Fc)

    # 有效输出站点：loss_unmask_targets 里的目标全部站点参与（浓度 118），其余沿用低流量掩码（通量 112）
    UNMASK = set(cfg.get('loss_unmask_targets', []) or [])
    if tgt in UNMASK:
        keep = np.ones(nw, dtype=bool)
        print(f'目标 {tgt} 不掩码 -> 有效输出站点 {int(keep.sum())}')
    else:
        sm = pd.read_csv('data/dataset/site_mask.csv', encoding='utf-8-sig')
        mm = {str(a): bool(b) for a, b in zip(sm['site'].astype(str), sm['keep'])}
        keep = np.array([mm[str(s)] for s in wn])
        print(f'目标 {tgt} 使用低流量掩码 -> 有效输出站点 {int(keep.sum())}')
    vis = torch.where(torch.tensor(keep, device='cuda'))[0]
    V = len(vis)
    print(f'测试月 {Tn}，有效输出站点 {V}，IG 步数 {S}')

    # ---------- IG：对 112 个站点输出同时批量 VJP ----------
    gX_sum = torch.zeros(V, nw, Tn, Fw, device='cuda', dtype=torch.float32)
    gC_sum = torch.zeros(V, nc, Tn, Fc, device='cuda', dtype=torch.float32)
    eye = torch.eye(V, device='cuda')
    t0 = time.time()
    for s in range(S):
        a = (s + 0.5) / S
        Xs = (a * Xw).detach().requires_grad_(True)
        Cs = (a * Cc).detach().requires_grad_(True)
        out = model(FrameDS(Xs, Cs, edge_index))[:, :, 0]        # [N,60]
        out_s = out[vis].sum(dim=1)                               # [V]
        gx, gc = torch.autograd.grad(out_s, [Xs, Cs], grad_outputs=eye,
                                     is_grads_batched=True)
        gX_sum += gx.detach()
        gC_sum += gc.detach()
        del Xs, Cs, out, out_s, gx, gc
        if (s + 1) % 4 == 0 or s == S - 1:
            torch.cuda.empty_cache()
            el = time.time() - t0
            print(f'  IG step {s+1}/{S}, 已用 {el/60:.2f} min, 预计剩余 {el/(s+1)*(S-s-1)/60:.2f} min')

    avg_gX = (gX_sum / S).cpu().numpy().astype(np.float64)        # [V,N,60,Fw]
    avg_gC = (gC_sum / S).cpu().numpy().astype(np.float64)        # [V,Nc,60,Fc]
    Xw_np = Xw.cpu().numpy().astype(np.float64)
    Cc_np = Cc.cpu().numpy().astype(np.float64)
    IG_X = avg_gX * Xw_np[None]                                   # signed [V,N,60,Fw]
    IG_C = avg_gC * Cc_np[None]                                   # signed [V,Nc,60,Fc]

    # ---------- 全局（池化）归因：F = Σ_i F_i ----------
    pooled_gX = gX_sum.sum(dim=0).cpu().numpy().astype(np.float64) / S   # [N,60,Fw]
    pooled_gC = gC_sum.sum(dim=0).cpu().numpy().astype(np.float64) / S   # [Nc,60,Fc]
    pooled_IG_X = pooled_gX * Xw_np
    pooled_IG_C = pooled_gC * Cc_np

    # 逐变量重要性（两种汇总口径）：
    #  mean_abs: 先对节点与时间取 |IG| 均值，再按大类求和（与既往归因报告口径一致）
    #  total:    对全部输入坐标的 |IG| 求和（坐标总数不同会权重不同，作对照）
    imp_w_mean = np.abs(pooled_IG_X).mean(axis=(0, 1))             # [Fw]
    imp_c_mean = np.abs(pooled_IG_C).mean(axis=(0, 1))             # [Fc]
    imp_w_sum = np.abs(pooled_IG_X).sum(axis=(0, 1)) / Tn          # [Fw]
    imp_c_sum = np.abs(pooled_IG_C).sum(axis=(0, 1)) / Tn          # [Fc]
    total_mean = imp_w_mean.sum() + imp_c_mean.sum()
    total_sum = imp_w_sum.sum() + imp_c_sum.sum()

    var_rows = []
    for f, v in enumerate(water_vars):
        var_rows.append(dict(variable=v, node_type='water', category=var_cat[v],
                             category_label=cat_labels[cat_codes.index(var_cat[v])],
                             abs_IG_mean=imp_w_mean[f],
                             share_pct=100 * imp_w_mean[f] / total_mean,
                             abs_IG_total_coord=imp_w_sum[f],
                             share_pct_total_coord=100 * imp_w_sum[f] / total_sum))
    for f, v in enumerate(city_vars):
        var_rows.append(dict(variable=v, node_type='city', category='city_socio',
                             category_label='城市-社会经济（7 维）',
                             abs_IG_mean=imp_c_mean[f],
                             share_pct=100 * imp_c_mean[f] / total_mean,
                             abs_IG_total_coord=imp_c_sum[f],
                             share_pct_total_coord=100 * imp_c_sum[f] / total_sum))
    gv = pd.DataFrame(var_rows).sort_values('share_pct', ascending=False).reset_index(drop=True)
    gv.insert(0, 'rank', np.arange(1, len(gv) + 1))
    gv.to_csv(os.path.join(out_dir, 'global_variable_IG.csv'), index=False, encoding='utf-8-sig')

    cat_rows = []
    for code, label in zip(cat_codes, cat_labels):
        sub = gv[gv['category'] == code]
        cat_rows.append(dict(category=code, category_label=label, n_vars=int(len(sub)),
                             abs_IG_mean_sum=float(sub['abs_IG_mean'].sum()),
                             share_pct=float(sub['share_pct'].sum()),
                             abs_IG_total_coord=float(sub['abs_IG_total_coord'].sum()),
                             share_pct_total_coord=float(sub['share_pct_total_coord'].sum())))
    gc = pd.DataFrame(cat_rows).sort_values('share_pct', ascending=False).reset_index(drop=True)
    gc.to_csv(os.path.join(out_dir, 'global_category_IG.csv'), index=False, encoding='utf-8-sig')

    # ---------- 逐站点汇总 ----------
    absX = np.abs(IG_X)                                           # [V,N,60,Fw]
    absC = np.abs(IG_C)                                           # [V,Nc,60,Fc]
    own_node = vis.cpu().numpy()                                  # [V] 站点自身在 118 节点中的下标
    ar = np.arange(V)
    own_var = absX[ar, own_node, :, :].mean(axis=1)               # [V,Fw] 自身水特征
    water_var_each = absX.mean(axis=2).sum(axis=1)                # [V,Fw] 全图水节点合计
    up_var = water_var_each - own_var                             # [V,Fw] 其余（上游/邻站）
    city_var = absC.mean(axis=2).sum(axis=1)                      # [V,Fc] 全部城市
    total_var_mass = own_var.sum(1) + up_var.sum(1) + city_var.sum(1)   # [V]

    def pct(x, tot):
        return 100.0 * x / np.maximum(tot, 1e-30)

    # 宽表：站点 × 7 大类 + 范围分解
    site_rows = []
    for vi, j in enumerate(own_node):
        row = dict(station=str(wn[j]), station_idx=int(j), n_months=Tn,
                   total_mass=float(total_var_mass[vi]))
        for code, label in zip(cat_codes[:-1], cat_labels[:-1]):
            fidx = w_idx_cat[code]
            row[f'{code}_pct'] = float(pct(own_var[vi, fidx].sum() + up_var[vi, fidx].sum(),
                                           total_var_mass[vi]))
        row['city_socio_pct'] = float(pct(city_var[vi].sum(), total_var_mass[vi]))
        row['own_water_pct'] = float(pct(own_var[vi].sum(), total_var_mass[vi]))
        row['upstream_water_pct'] = float(pct(up_var[vi].sum(), total_var_mass[vi]))
        # 主导大类 / 主导变量
        shares = {code: row[f'{code}_pct'] for code in cat_codes}
        top_cat = max(shares, key=shares.get)
        row['dominant_category'] = top_cat
        row['dominant_category_label'] = cat_labels[cat_codes.index(top_cat)]
        row['dominant_category_pct'] = shares[top_cat]
        var_tot = np.concatenate([own_var[vi] + up_var[vi], city_var[vi]])
        var_names_all = water_vars + city_vars
        vshare = pct(var_tot, total_var_mass[vi])
        topv = int(np.argmax(vshare))
        row['dominant_variable'] = var_names_all[topv]
        row['dominant_variable_pct'] = float(vshare[topv])
        site_rows.append(row)
    sc = pd.DataFrame(site_rows).sort_values(['station_idx']).reset_index(drop=True)
    sc.to_csv(os.path.join(out_dir, 'per_site_category_IG.csv'), index=False, encoding='utf-8-sig')

    long_rows = []
    for vi, j in enumerate(own_node):
        for code, label in zip(cat_codes, cat_labels):
            if code == 'city_socio':
                sh = pct(city_var[vi, :].sum(), total_var_mass[vi])
            else:
                fidx = w_idx_cat[code]
                sh = pct(own_var[vi, fidx].sum() + up_var[vi, fidx].sum(), total_var_mass[vi])
            long_rows.append(dict(station=str(wn[j]), station_idx=int(j), category=code,
                                  category_label=label, share_pct=float(sh)))
    sl = pd.DataFrame(long_rows)
    sl.to_csv(os.path.join(out_dir, 'per_site_category_IG_long.csv'), index=False,
              encoding='utf-8-sig')

    # 范围表
    scope_rows = []
    for vi, j in enumerate(own_node):
        scope_rows.append(dict(
            station=str(wn[j]), station_idx=int(j),
            own_water_pct=float(pct(own_var[vi].sum(), total_var_mass[vi])),
            upstream_water_pct=float(pct(up_var[vi].sum(), total_var_mass[vi])),
            city_socio_pct=float(pct(city_var[vi].sum(), total_var_mass[vi]))))
    ss = pd.DataFrame(scope_rows).sort_values('station_idx').reset_index(drop=True)
    ss.to_csv(os.path.join(out_dir, 'per_site_scope_IG.csv'), index=False, encoding='utf-8-sig')

    # 逐站点 × 逐变量（长表）
    vs_rows = []
    for vi, j in enumerate(own_node):
        tot = total_var_mass[vi]
        for f, v in enumerate(water_vars):
            vs_rows.append(dict(
                station=str(wn[j]), station_idx=int(j), variable=v, node_type='water',
                category=var_cat[v], category_label=cat_labels[cat_codes.index(var_cat[v])],
                abs_mass=float(own_var[vi, f] + up_var[vi, f]),
                share_pct=float(pct(own_var[vi, f] + up_var[vi, f], tot)),
                own_share_pct=float(pct(own_var[vi, f], tot)),
                upstream_share_pct=float(pct(up_var[vi, f], tot))))
        for f, v in enumerate(city_vars):
            vs_rows.append(dict(
                station=str(wn[j]), station_idx=int(j), variable=v, node_type='city',
                category='city_socio', category_label='城市-社会经济（7 维）',
                abs_mass=float(city_var[vi, f]), share_pct=float(pct(city_var[vi, f], tot)),
                own_share_pct=np.nan, upstream_share_pct=np.nan))
    vs = pd.DataFrame(vs_rows)
    vs['rank'] = vs.groupby('station')['share_pct'].rank(ascending=False, method='first').astype(int)
    cols = ['station', 'station_idx', 'variable', 'node_type', 'category', 'category_label',
            'abs_mass', 'share_pct', 'own_share_pct', 'upstream_share_pct', 'rank']
    vs[cols].to_csv(os.path.join(out_dir, 'per_site_variable_IG.csv'), index=False,
                    encoding='utf-8-sig')

    # 全局范围（按逐站点 |IG| 汇总）
    scope_global = pd.DataFrame([
        dict(scope='own_station', label='本节点水特征', abs_IG_mass=float(own_var.sum()),
             share_pct=float(pct(own_var.sum(), own_var.sum() + up_var.sum() + city_var.sum()))),
        dict(scope='upstream_water', label='其他水节点（河网传递）',
             abs_IG_mass=float(up_var.sum()),
             share_pct=float(pct(up_var.sum(), own_var.sum() + up_var.sum() + city_var.sum()))),
        dict(scope='city_socio', label='城市社会经济输入', abs_IG_mass=float(city_var.sum()),
             share_pct=float(pct(city_var.sum(), own_var.sum() + up_var.sum() + city_var.sum()))),
    ])
    scope_global.to_csv(os.path.join(out_dir, 'global_scope_IG.csv'), index=False,
                        encoding='utf-8-sig')

    # ---------- 汇总信息 ----------
    mean_share = {code: float(sc[f'{code}_pct'].mean()) for code in cat_codes}
    med_share = {code: float(sc[f'{code}_pct'].median()) for code in cat_codes}
    dom_counts = sc['dominant_category'].value_counts().to_dict()
    summary = dict(
        model_dir=model_dir, target=tgt,
        attribution='Integrated Gradients (zero baseline = train-mean in normalized space)',
        alpha_rule='midpoint', steps=S, period='test years 2003/2008/2013/2018/2022 (60 months)',
        n_valid_output_sites=V, mask='low-flow mask (112 valid stations); all nodes kept in graph',
        baseline=0.0, feature_order=dict(water=water_vars, city=city_vars),
        category_map={code: {'label': label,
                             'variables': (cols if code != 'city_socio' else city_vars)}
                      for (code, label, cols) in WATER_CATS} | {
            'city_socio': {'label': '城市-社会经济（7 维）', 'variables': city_vars}},
        global_category_share_pct={r['category']: round(float(r['share_pct']), 4)
                                   for _, r in gc.iterrows()},
        global_category_share_pct_total_coord={r['category']: round(float(r['share_pct_total_coord']), 4)
                                               for _, r in gc.iterrows()},
        global_scope_share_pct={r['scope']: round(float(r['share_pct']), 4)
                                for _, r in scope_global.iterrows()},
        per_site_mean_category_share_pct={k: round(v, 4) for k, v in mean_share.items()},
        per_site_median_category_share_pct={k: round(v, 4) for k, v in med_share.items()},
        per_site_dominant_category_counts={k: int(v) for k, v in dom_counts.items()},
        per_site_mean_scope_pct={c: round(float(ss[c].mean()), 4) for c in
                                 ['own_water_pct', 'upstream_water_pct', 'city_socio_pct']},
        runtime_min=round((time.time() - t_all) / 60, 2),
    )
    with open(os.path.join(out_dir, 'IG_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---------- 图 ----------
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cat_en = {'static_hydro': 'Static-hydrology', 'static_soil': 'Static-soil',
              'static_terrain': 'Static-terrain', 'static_climate': 'Static-climate',
              'dyn_wq': 'Dynamic-WQ', 'dyn_met': 'Dynamic-met', 'city_socio': 'City-socioeconomic'}
    # 1) 全局大类条形图
    gcs = gc.sort_values('share_pct')
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    colors = ['#c0392b' if c != 'city_socio' else '#2e6fb3' for c in gcs['category']]
    bars = ax.barh([cat_en.get(c, c) for c in gcs['category']], gcs['share_pct'], color=colors)
    for b, v in zip(bars, gcs['share_pct']):
        ax.text(v + 0.4, b.get_y() + b.get_height() / 2, f'{v:.1f}%', va='center', fontsize=8)
    ax.set_xlabel('IG share (%)')
    ax.set_title(f'Global IG attribution by driver category ({tgt}, test period, {V} sites)',
                 fontsize=10)
    ax.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'global_category_IG.png'), dpi=180)
    plt.close(fig)

    # 2) 全局变量条形图
    gvr = gv.sort_values('share_pct')
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    colors = ['#c0392b' if nt == 'water' else '#2e6fb3' for nt in gvr['node_type']]
    bars = ax.barh(gvr['variable'], gvr['share_pct'], color=colors)
    for b, v in zip(bars, gvr['share_pct']):
        ax.text(v + 0.12, b.get_y() + b.get_height() / 2, f'{v:.1f}%', va='center', fontsize=7)
    ax.set_xlabel('IG share (%)')
    ax.set_title(f'Global IG attribution by input variable ({tgt}, test period)', fontsize=10)
    ax.tick_params(axis='y', labelsize=7.5)
    ax.grid(axis='x', alpha=0.25)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'global_variable_IG.png'), dpi=180)
    plt.close(fig)

    # 3) 逐站点 × 大类热图（按主导大类分组、组内按主导占比降序）
    order = []
    for code in cat_codes:
        sub = sc[sc['dominant_category'] == code].sort_values('dominant_category_pct', ascending=False)
        order.append(sub)
    sc_sorted = pd.concat(order, ignore_index=True)
    mat = sc_sorted[[f'{c}_pct' for c in cat_codes]].to_numpy()
    fig, ax = plt.subplots(figsize=(7.6, 11.5))
    vmax = max(20.0, float(np.ceil(mat.max() / 10.0) * 10.0))
    im = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0, vmax=vmax)
    ax.set_xticks(range(len(cat_codes)))
    ax.set_xticklabels([cat_en[c] for c in cat_codes], rotation=35, ha='right', fontsize=8)
    ys = list(range(0, len(sc_sorted), 5))
    ax.set_yticks(ys)
    ax.set_yticklabels([sc_sorted['station'].iloc[i] for i in ys], fontsize=6)
    ax.set_ylabel('Station (sorted by dominant category)')
    ax.set_title(f'Per-site IG attribution by driver category ({tgt}, test period, %)',
                 fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(f'Share (%)  (scale 0-{vmax:.0f})')
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, 'per_site_category_heatmap.png'), dpi=170)
    plt.close(fig)

    # 控制台摘要
    print('\n===== 全局 IG（主口径 share_pct，按变量均值汇总） =====')
    print(gc[['category_label', 'n_vars', 'share_pct', 'share_pct_total_coord']].round(2).to_string(index=False))
    print('\n===== 全局范围（逐站点 |IG| 汇总） =====')
    print(scope_global[['label', 'share_pct']].round(2).to_string(index=False))
    print('\n===== 逐站点平均大类占比 =====')
    print(pd.DataFrame({'category': cat_codes, 'mean_pct': [mean_share[c] for c in cat_codes],
                        'median_pct': [med_share[c] for c in cat_codes]}).round(2).to_string(index=False))
    print('\n主导大类站点数:', dom_counts)
    print('\n已输出:', out_dir)
    print('用时:', round((time.time() - t_all) / 60, 2), 'min')


if __name__ == '__main__':
    main()
