"""C2WGATModel 逐城市归因：城市 j 对其影响节点（直接相连站点）与下游节点的 TN 贡献。

方法（一阶，与整体 IG 互证）：
  对每个测试输出站点 k、每个测试月块，令 f_k = Σ_t y_TN(t,k)；
  反传得 ∂f_k/∂x_city（城市 7 维输入），
  A[k, j] = Σ_{t, ch} ∂f_k/∂x_city[t,j,ch] * x_city[t,j,ch]（signed），并记录 |·| 作为强度。
  拓扑分层：hop=0 为城市 j 的 city2water 直接影响节点；hop>=1 为从影响节点沿
  water->flows_to->water 有向边可达的下游节点（BFS 最短跳数）；-1 为不可达（应为 0）。
  同时导出 city2water 注意力 alpha 的测试期均值/标准差与每条边偏置。
"""
import json
import os
import sys

import networkx as nx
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
    cfg.get('train_config')['model'], cfg.get('train_config')['hidden'],
    cfg.get('train_config').get('tag', ''))
model = T_.load_latest_model(model_dir).to('cuda').eval()
print('模型:', model_dir)

test_years = [2003, 2008, 2013, 2018, 2022]
yrs = np.array([x.year for x in dates])
test_idx = np.where(np.isin(yrs, test_years))[0]
ds = HeteroDataset(Xn, Yn, Cn, edge_n, d['edge_index'])
Xw_t = torch.stack([Xn[:, i, :] for i in test_idx], dim=1).to('cuda')   # [N,60,20]
Xc_t = torch.stack([Cn[:, i, :] for i in test_idx], dim=1).to('cuda')   # [Nc,60,7]

e_c2w = d['edge_index'][EDGE_CITY_WATER].cpu().numpy()      # [2,E] src city, dst water
e_w2w = d['edge_index'][EDGE_WATER].cpu().numpy()           # [2,117] src->dst


class _Seq:
    def __init__(self, X, C, start, length=12):
        self.X, self.C, self.start, self.length = X, C, start, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        data = ds[test_idx[self.start + i]]
        data['water'].x = self.X[:, i]
        data['city'].x_dyn = self.C[:, i]
        return data


# ---------- 逐站点 f_k 反传：A[k, j] ----------
A_signed = np.zeros((nw, nc), dtype=np.float64)
A_abs = np.zeros((nw, nc), dtype=np.float64)
for b in range(5):
    Xb = Xw_t[:, 12 * b:12 * b + 12].clone().detach().requires_grad_(True)
    Cb = Xc_t[:, 12 * b:12 * b + 12].clone().detach().requires_grad_(True)
    seq = _Seq(Xb, Cb, 0)       # start unused because we index via _Block
    # 注意: _Seq 用 test_idx[self.start+i]；这里 start=0 会错位，故直接在本块上取
    frames = [ds[test_idx[12 * b + t]] for t in range(12)]

    class _Blk:
        def __len__(self):
            return 12

        def __getitem__(self, i):
            fr = frames[i]
            fr['water'].x = Xb[:, i]
            fr['city'].x_dyn = Cb[:, i]
            return fr

    out = model(_Blk())[:, :, 0]        # [Nw, 12] TN 标准化输出
    for k in range(nw):
        if Cb.grad is not None:
            Cb.grad = None
        loss = out[k].sum()
        loss.backward(retain_graph=(k < nw - 1))
        gc = Cb.grad.detach()           # [Nc,12,7]
        A_signed[k] += (gc * Cb.detach()).sum(dim=(1, 2)).cpu().numpy()
        A_abs[k] += (gc * Cb.detach()).abs().sum(dim=(1, 2)).cpu().numpy()
    del out, Xb, Cb
    torch.cuda.empty_cache()
    print(f'block {b + 1}/5 done')

# ---------- 注意力 alpha（测试期） ----------
alphas = []
with torch.no_grad():
    for b in range(5):
        frames = [ds[test_idx[12 * b + t]] for t in range(12)]
        Xb = Xw_t[:, 12 * b:12 * b + 12]
        Cb = Xc_t[:, 12 * b:12 * b + 12]

        class _Blk2:
            def __len__(self):
                return 12

            def __getitem__(self, i):
                fr = frames[i]
                fr['water'].x = Xb[:, i]
                fr['city'].x_dyn = Cb[:, i]
                return fr

        _, al = model(_Blk2(), return_attention=True)
        alphas.append(al)
al = np.concatenate(alphas, axis=0)          # [60, E]
einfo = pd.DataFrame({
    'src_city_idx': e_c2w[0], 'dst_water_idx': e_c2w[1],
    'city': [str(cn[i]) for i in e_c2w[0]], 'station': [str(wn[j]) for j in e_c2w[1]],
    'alpha_mean_test': al.mean(0), 'alpha_std_test': al.std(0),
    'edge_bias': model.c2w_attn.edge_bias.detach().cpu().numpy()})
einfo.to_csv(os.path.join(model_dir, 'city2water_attention_test.csv'), index=False,
             encoding='utf-8-sig')

# ---------- 拓扑：影响节点 & 下游跳数 ----------
G = nx.DiGraph()
G.add_nodes_from(range(nw))
for a, bb in e_w2w.T:
    G.add_edge(int(a), int(bb))

attr_rows = []
summary_rows = []
for j in range(nc):
    edges_j = np.where(e_c2w[0] == j)[0]
    if len(edges_j) == 0:
        continue
    impact = sorted(set(int(e_c2w[1, e]) for e in edges_j))
    dist = {}
    for s in impact:
        for node, dd in nx.single_source_shortest_path_length(G, s).items():
            if node not in dist or dd < dist[node]:
                dist[node] = dd
    for k in range(nw):
        hop = dist.get(k, -1)
        if hop == 0:
            cat = '影响节点'
        elif hop > 0:
            cat = '下游节点'
        else:
            cat = '不可达'
        attr_rows.append(dict(city=str(cn[j]), city_idx=j, station=str(wn[k]), station_idx=k,
                              hop=hop, category=cat,
                              attr_signed=float(A_signed[k, j]), attr_abs=float(A_abs[k, j])))
    imp_sum = float(sum(A_signed[k, j] for k in range(nw) if dist.get(k, -1) == 0))
    imp_abs = float(sum(A_abs[k, j] for k in range(nw) if dist.get(k, -1) == 0))
    down_nodes = [k for k in range(nw) if dist.get(k, -1) > 0]
    down_sum = float(sum(A_signed[k, j] for k in down_nodes))
    down_abs = float(sum(A_abs[k, j] for k in down_nodes))
    summary_rows.append(dict(
        city=str(cn[j]), city_idx=j, n_edges=int(len(edges_j)), n_impact_nodes=len(impact),
        n_downstream_nodes=len(down_nodes),
        alpha_edge_mean=float(al[:, edges_j].mean()),
        impact_attr_signed=imp_sum, impact_attr_abs=imp_abs,
        downstream_attr_signed=down_sum, downstream_attr_abs=down_abs,
        total_attr_abs=float(A_abs[:, j].sum()),
    ))

attr_df = pd.DataFrame(attr_rows)
attr_df.to_csv(os.path.join(model_dir, 'city_station_TN_attribution.csv'), index=False,
               encoding='utf-8-sig')
sum_df = pd.DataFrame(summary_rows).sort_values('total_attr_abs', ascending=False)
sum_df['abs_share_%'] = 100 * sum_df['total_attr_abs'] / sum_df['total_attr_abs'].sum()
sum_df.to_csv(os.path.join(model_dir, 'city_TN_contribution_summary.csv'), index=False,
              encoding='utf-8-sig')

print('\n逐城市 TN 贡献（按 |贡献| 排序前 12）：')
cols = ['city', 'n_edges', 'n_impact_nodes', 'n_downstream_nodes', 'alpha_edge_mean',
        'impact_attr_signed', 'downstream_attr_signed', 'total_attr_abs', 'abs_share_%']
print(sum_df[cols].head(12).round(4).to_string(index=False))

imp_tot = sum_df['impact_attr_abs'].sum()
down_tot = sum_df['downstream_attr_abs'].sum()
print(f"\n全部有边城市: 影响节点 |贡献| 合计 {imp_tot:.4f}（{100*imp_tot/(imp_tot+down_tot):.1f}%），"
      f"下游节点 |贡献| 合计 {down_tot:.4f}（{100*down_tot/(imp_tot+down_tot):.1f}%）")
print('不可达节点 |贡献| 合计:', round(float(attr_df[attr_df['category'] == '不可达']['attr_abs'].sum()), 6))
print('输出:', model_dir, 'city_station_TN_attribution.csv / city_TN_contribution_summary.csv')
