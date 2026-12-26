"""C2WGATModel：城市→站点交叉注意力 + 河网 GAT（去掉异构图 HGT）。

结构（逐月独立前向，无时间状态；按年块冷启动仅为评估口径）：
    1. 水节点编码：静态属性 MLP 嵌入(static_embed_dim) + 动态线性投影 -> water_proj
    2. 城市编码：city_proj 将 7 维城市社会经济映射到 H 维
    3. 城市→站点交叉注意力（子模块 CityToWaterAttention，见 city2water_attention.py）：
         对每条 city->water 边 e=(j->i)：
           score_e = (q_i · k_j)/sqrt(H) + b_e；alpha=softmax_j；m_i=sum_j alpha_ij v_j
    4. 水节点间传输：GATConv 沿 water flows_to 边传播（层间残差 + ReLU；默认 3 层）
    5. 读出：共享 MLP([s, x_water, m_city]) -> output_size，再乘逐站点仿射校正 out_scale/out_bias
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from .city2water_attention import CityToWaterAttention

EDGE_WATER = ('water', 'flows_to', 'water')
EDGE_CITY_WATER = ('city', 'impact', 'water')


class C2WGATModel(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        water_feat = int(kwargs.get('water_dyn_feat'))
        city_dyn_feat = int(kwargs.get('city_dyn_feat'))
        self.hidden_size = int(kwargs.get('hidden_size', 64))
        self.output_size = int(kwargs.get('output_size', 1))
        drop_rate = kwargs.get('drop_rate', 0.3)
        self.device = kwargs.get('device')
        edge_index_dict = kwargs.get('edge_index_dict') or {}

        # 静态属性 -> 站点嵌入；动态 -> 线性
        self.static_dim = int(kwargs.get('static_feat_dim', 0) or 0)
        static_embed_dim = int(kwargs.get('static_embed_dim', 0) or 0)
        self.use_static_embed = self.static_dim > 0 and static_embed_dim > 0
        dyn_dim = water_feat - self.static_dim if self.use_static_embed else water_feat

        if self.use_static_embed:
            self.static_enc = nn.Sequential(
                nn.Linear(self.static_dim, static_embed_dim),
                nn.ReLU(),
                nn.Linear(static_embed_dim, self.hidden_size),
                nn.ReLU())
            self.water_proj = nn.Sequential(
                nn.Linear(dyn_dim, self.hidden_size),
                nn.ReLU())
        else:
            self.water_proj = nn.Sequential(
                nn.Linear(water_feat, self.hidden_size),
                nn.ReLU())

        self.city_proj = nn.Sequential(
            nn.Linear(city_dyn_feat, self.hidden_size),
            nn.ReLU())

        # 城市 -> 站点交叉注意力：独立子模块，注册在主模型中
        n_c2w = 0
        if EDGE_CITY_WATER in edge_index_dict:
            n_c2w = int(edge_index_dict[EDGE_CITY_WATER].size(1))
        self.c2w_attn = CityToWaterAttention(self.hidden_size, n_c2w)

        # 水节点之间：保留 GAT（单头；支持多层，层间残差 + ReLU 防过平滑）
        self.gat_layers = int(kwargs.get('gat_layers', 1) or 1)
        self.gat_convs = nn.ModuleList([
            GATConv(self.hidden_size, self.hidden_size, heads=1, concat=False,
                    dropout=drop_rate)
            for _ in range(self.gat_layers)
        ])

        # 读出：宽分支 = 隐状态 + 当前观测编码 + 城市上下文
        self.predictor = nn.Sequential(
            nn.Linear(self.hidden_size * 3, self.hidden_size),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(self.hidden_size, self.output_size))

        # 逐站点仿射校正
        self.site_calibration = bool(kwargs.get('site_calibration', False))
        if self.site_calibration:
            n_sites = int(kwargs.get('num_water_nodes', 0) or 0)
            if n_sites <= 0:
                raise ValueError("site_calibration 需要在 kwargs 里传 num_water_nodes")
            self.out_scale = nn.Parameter(torch.ones(n_sites, 1, self.output_size))
            self.out_bias = nn.Parameter(torch.zeros(n_sites, 1, self.output_size))

    def encode_water(self, x_water):
        if self.use_static_embed:
            x_s = x_water[..., :self.static_dim]
            x_d = x_water[..., self.static_dim:]
            return self.water_proj(x_d) + self.static_enc(x_s)
        return self.water_proj(x_water)

    def forward(self, dataset, return_attention=False):
        first = dataset[0]
        num_water = first['water'].x.size(0)
        dev = self.device

        outs, xw_list, m_list, attn_list = [], [], [], []

        for t in range(len(dataset)):
            data = dataset[t]
            xw = self.encode_water(data['water'].x.to(dev))          # [Nw, H]
            xc = data['city'].x_dyn.to(dev)                          # [Nc, 7]
            h_city = self.city_proj(xc)                               # [Nc, H]

            # ---- 城市 -> 站点交叉注意力（独立模块 CityToWaterAttention）----
            e_c2w = data[EDGE_CITY_WATER].edge_index.to(dev)          # [2, E]
            m_city, alpha = self.c2w_attn(xw, h_city, e_c2w)          # [Nw,H], [E]

            # ---- 节点输入：当前观测 + 城市上下文（无时间状态）----
            u = xw + m_city

            # ---- 水节点之间：保留 GAT（有向 water->flows_to->water）----
            e_water = data[EDGE_WATER].edge_index.to(dev)
            if self.gat_layers == 1:
                s = self.gat_convs[0](u, e_water)
            else:
                s = u
                for li, conv in enumerate(self.gat_convs):
                    h_next = conv(s, e_water)
                    s = h_next + s                       # 残差连接，缓解过平滑
                    if li < self.gat_layers - 1:
                        s = F.relu(s)

            outs.append(s)
            xw_list.append(xw)
            m_list.append(m_city)
            if return_attention:
                attn_list.append(alpha.detach().cpu().numpy())

        h = torch.stack(outs, dim=1)          # [N, T, H]
        X = torch.stack(xw_list, dim=1)       # [N, T, H]
        M = torch.stack(m_list, dim=1)        # [N, T, H]
        pred = self.predictor(torch.cat([h, X, M], dim=-1))
        if self.site_calibration:
            pred = pred * self.out_scale + self.out_bias
        if return_attention:
            return pred, np.stack(attn_list, axis=0)   # [T, E] 每月 city->water 注意力
        return pred
