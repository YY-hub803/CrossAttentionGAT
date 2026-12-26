import torch
import torch.nn as nn
import numpy as np

class MaskedRMSELoss(nn.Module):
    """带站点掩码的 RMSE，可用于单输出（只预测浓度）或双输出。

    output [N, T, F_out]；target [N, T, F_tgt]。当两者通道数不同时，
    只取 target 的前 F_out 个通道参与损失（对应"只用浓度监督"）。
    mask: [N] 布尔，False 的节点不参与。
    """

    def __init__(self, mask=None):
        super().__init__()
        if mask is None:
            self.mask = None
        else:
            m = torch.as_tensor(mask, dtype=torch.bool)
            self.register_buffer('mask', m)
            if m.ndim not in (1, 2):
                raise ValueError("MaskedRMSELoss 的 mask 形状应为 [N] 或 [N, F]")

    def forward(self, output, target):
        if target.shape[-1] != output.shape[-1]:
            target = target[..., :output.shape[-1]]
        w = torch.ones_like(output)
        if self.mask is not None:
            m = self.mask.to(output.device).float()
            if m.ndim == 1:                       # [N]：所有通道共用
                w = m.view(-1, 1, 1).expand_as(output)
            else:                                  # [N, F]：逐通道掩码
                w = m.view(m.shape[0], 1, m.shape[1]).expand_as(output)
        sq = (output - target) ** 2 * w
        return torch.sqrt(sq.sum() / w.sum().clamp_min(1.0))


class FluxConsistencyLoss(nn.Module):
    """多任务损失：浓度 + 通量 的 RMSE，外加物理一致性约束。

    pred / target: [N, T, F]，F=2（通道 0 = 浓度，通道 1 = 通量），均在标准化空间。
    物理关系：flux (g/s) = C (mg/L) × Q (m³/s)。取对数后
              log10(flux) - log10(C) = log10(Q)
    观测本身的通量就是 C×Q 算出来的，所以 (目标通量 - 目标浓度) 恰好等于 log10(Q)，
    无需再单独传流量张量，也就不存在批次时间片对齐的问题。

    约束项惩罚 (预测通量 - 预测浓度) 与 (观测通量 - 观测浓度) 的偏离。

    mask: [N] 布尔张量，False 的节点（低流量内部节点）不参与 loss。
    """

    def __init__(self, y_mean, y_std, weight=0.1, mask=None):
        super().__init__()
        y_mean = torch.as_tensor(y_mean, dtype=torch.float32)
        y_std = torch.as_tensor(y_std, dtype=torch.float32)
        if y_mean.dim() == 1:
            y_mean = y_mean.view(1, 1, -1)
            y_std = y_std.view(1, 1, -1)
        # 目标统计量：[1,1,F]（全局标准化，按节点/时间广播）；兼容旧统计量的 [N,1,F] 形状
        self.register_buffer('y_mean', y_mean)
        self.register_buffer('y_std', y_std)
        if mask is None:
            self.mask = None
        else:
            self.register_buffer('mask', torch.as_tensor(mask, dtype=torch.bool))
        self.weight = float(weight)

    def _weights(self, like):
        if self.mask is None:
            return torch.ones_like(like)
        return self.mask.float().view(-1, 1, 1).expand_as(like)

    def forward(self, output, target):
        if output.shape[-1] < 2:
            raise ValueError("FluxConsistencyLoss 需要两个输出通道（浓度、通量）")
        w = self._weights(output)
        sq = (output - target) ** 2 * w
        rmse = torch.sqrt(sq.sum() / w.sum().clamp_min(1.0))

        # 反标准化回 log10 空间，比较"通量-浓度"的对数差（等于 log10(流量)）
        m, s = self.y_mean, self.y_std
        pred_c = output[..., 0:1] * s[..., 0:1] + m[..., 0:1]
        pred_f = output[..., 1:2] * s[..., 1:2] + m[..., 1:2]
        obs_c = target[..., 0:1] * s[..., 0:1] + m[..., 0:1]
        obs_f = target[..., 1:2] * s[..., 1:2] + m[..., 1:2]
        dev = (pred_f - pred_c) - (obs_f - obs_c)
        w2 = w[..., 0:1]
        dev_rmse = torch.sqrt(((dev ** 2) * w2).sum() / w2.sum().clamp_min(1.0))

        return rmse + self.weight * dev_rmse


class RMSELoss(nn.Module):
    def __init__(self):
        super(RMSELoss, self).__init__()

    def forward(self, output, target):
        """
        output: [B, N, T, F]
        target: [B, N, T, F]
        mask:   [B, N, T, F]
        """

        # 平方误差
        mse = torch.mean((output - target) ** 2)
        rmse = torch.sqrt(mse)

        return rmse

class MSELoss(nn.Module):
    def __init__(self):
        super(MSELoss, self).__init__()

    def forward(self, output, target):
        return torch.mean((output - target) ** 2)

class NSELoss(nn.Module):
    def __init__(self):
        super(NSELoss, self).__init__()

    def forward(self, output, target):
        """
        output: [B, N, T, F]
        target: [B, N, T, F]
        mask:   [B, N, T, F]
        """

        # 分子：残差平方和
        numerator = torch.sum((output - target) ** 2)

        # 分母：真实值方差平方和
        mean_target = torch.mean(target)
        denominator = torch.sum((target - mean_target) ** 2)

        # 加上 1e-8 防止分母为 0
        nse = 1 - numerator / (denominator + 1e-8)

        return nse


class MAELoss(nn.Module):
    def __init__(self):
        super(MAELoss, self).__init__()

    def forward(self, output, target):
        return torch.mean(torch.abs(output - target))
class MixLoss(nn.Module):
    def __init__(self):
        super(MixLoss, self).__init__()
        self.mse = MSELoss()
        self.mae = MAELoss()
    def forward(self, output, target):
        return 0.4*self.mse(output, target) + 0.6*self.mae(output, target)

class HuberLoss(nn.Module):
    def __init__(self, delta=2.5):
        super(HuberLoss, self).__init__()
        self.delta = delta

    def forward(self, output, target):
        """
        output: [B, N, T, F]
        target: [B, N, T, F]
        """
        error = output - target
        abs_error = torch.abs(error)
        quadratic = torch.minimum(
            abs_error,
            torch.tensor(self.delta, device=output.device)
        )
        linear = abs_error - quadratic
        loss = 0.5 * quadratic**2 + self.delta * linear
        return torch.mean(loss)


class ImpHuberLoss(nn.Module):
    def __init__(self):
        super(ImpHuberLoss, self).__init__()
        self.huber = HuberLoss(delta=1.0)
        self.peak_threshold = 0.02
    def forward(self, output, target):
        base_loss = self.huber(output, target)
        weights = torch.where(torch.abs(target) > self.peak_threshold,
                            torch.tensor(3.0).to(target.device),
                            torch.tensor(1.0).to(target.device))

        return torch.mean(base_loss * weights)

def R2(output, target):
    mask = ~np.isnan(target)
    p0 = output[mask]
    t0 = target[mask]

    if len(t0) == 0:
        return np.nan

    ss_res = np.sum((t0 - p0) ** 2)
    ss_tot = np.sum((t0 - np.mean(t0)) ** 2)

    if ss_tot == 0:
        return np.nan

    return 1 - ss_res / ss_tot

def NSE(output, target):

    """
    用mask操作标记缺失值，只计算有值的位置
    :param output:[total_sample,1]
    :param target:[total_sample,1]
    :return:
    """
    mask = target == target
    p0 = output[mask]
    t0 = target[mask]

    numerator = np.sum((t0 - p0) ** 2)
    denominator = np.sum((t0- np.average(t0))** 2)

    NSE = 1 - numerator / denominator

    return NSE

def MAE(output, target):
    """
    用mask操作标记缺失值，只计算有值的位置
    :param output:[total_sample,1]
    :param target:[total_sample,1]
    :return:
    """
    mask = target == target
    p0 = output[mask]
    t0 = target[mask]
    N = len(t0)

    MAE = np.sum(np.abs(t0 - p0))/N
    return MAE

def RMSE(output, target):
    """
    用mask操作标记缺失值，只计算有值的位置
    :param output:[total_sample,1]
    :param target:[total_sample,1]
    :return:
    """
    mask = target == target
    p0 = output[mask]
    t0 = target[mask]
    N = len(t0)

    RMSE = np.sqrt(np.mean((t0 - p0)**2))

    return RMSE

def FHV(sim, obs, h=0.02):
    sim = np.array(sim)
    obs = np.array(obs)

    # 按观测值降序排序
    idx = np.argsort(obs)[::-1]

    n = int(len(obs) * h)
    sim_high = sim[idx][:n]
    obs_high = obs[idx][:n]

    return 100 * np.sum(sim_high - obs_high) / np.sum(obs_high)


def KGE(sim, obs):
    """
    Kling-Gupta Efficiency (KGE)

    :param sim: 模拟值
    :param obs: 观测值
    :return: kge, r, alpha, beta
    """

    # 去掉 NaN
    mask = ~np.isnan(obs)
    sim = sim[mask]
    obs = obs[mask]

    if len(obs) == 0:
        return np.nan, np.nan, np.nan, np.nan

    # 均值
    mean_sim = np.mean(sim)
    mean_obs = np.mean(obs)

    # 标准差
    std_sim = np.std(sim, ddof=1)
    std_obs = np.std(obs, ddof=1)

    # 防止除零
    if std_obs == 0 or mean_obs == 0:
        return np.nan, np.nan, np.nan, np.nan

    # 相关系数 r
    r = np.corrcoef(sim, obs)[0, 1]

    # α 和 β
    alpha = std_sim / std_obs
    beta = mean_sim / mean_obs

    # KGE
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

    return kge, r, alpha, beta