# -*- coding: utf-8 -*-
"""城市 -> 站点 交叉注意力（CityToWaterAttention）。

对每条 city -> water 候选边 e=(j -> i)：
    score_e = (q_i · k_j) / sqrt(H) + b_e
    alpha_i = softmax_{j in N_in(i)} score_e
    m_i     = sum_j alpha_ij * v_j
其中 q_i 来自水节点编码 x_water，k_j / v_j 来自城市节点编码 h_city；
b_e 是每条 city->water 边的可学习偏置（不使用固定 Pct 权重）。
"""
import torch
import torch.nn as nn
from torch_geometric.utils import softmax


class CityToWaterAttention(nn.Module):
    """城市节点到水节点的内容注意力（自注册子模块，可直接放入主模型）。"""

    def __init__(self, hidden_size, num_edges):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.q_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.v_proj = nn.Linear(self.hidden_size, self.hidden_size)
        self.edge_bias = nn.Parameter(torch.zeros(max(int(num_edges), 0)))

    def forward(self, x_water, h_city, edge_index):
        """x_water [Nw,H], h_city [Nc,H], edge_index [2,E] -> (m_city [Nw,H], alpha [E])."""
        num_water = x_water.size(0)
        src, dst = edge_index[0], edge_index[1]
        if self.edge_bias.numel() != src.numel():
            raise ValueError(f"city->water 边数 {src.numel()} 与偏置长度 "
                             f"{self.edge_bias.numel()} 不一致")
        q = self.q_proj(x_water)
        k = self.k_proj(h_city)
        v = self.v_proj(h_city)
        score = (q[dst] * k[src]).sum(-1) / (self.hidden_size ** 0.5) + self.edge_bias
        alpha = softmax(score, dst, num_nodes=num_water)
        msg = alpha.unsqueeze(-1) * v[src]
        m_city = torch.zeros(num_water, self.hidden_size,
                             device=x_water.device, dtype=x_water.dtype)
        m_city.index_add_(0, dst, msg)
        return m_city, alpha
