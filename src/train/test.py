import glob
import os

import numpy as np
import pandas as pd
import torch

from ..utils.crit import KGE, MAE, NSE, R2, RMSE


def load_latest_model(DIR_OUTPUT):
    """加载训练好的模型对象（优先 best_model.pt 完整模型）。"""
    preferred = os.path.join(DIR_OUTPUT, "best_model.pt")
    if os.path.exists(preferred):
        return torch.load(preferred, weights_only=False)

    model_files = glob.glob(os.path.join(DIR_OUTPUT, "*.pt"))
    if not model_files:
        raise FileNotFoundError("未能找到训练保存的模型文件，请检查训练是否成功保存。")
    latest_model_path = max(model_files, key=os.path.getmtime)
    return torch.load(latest_model_path, weights_only=False)


def _inverse(v, mean, std, transform, eps):
    """标准化空间 -> 物理量纲。

    mean/std 为全局统计量（[F] 或 [1,F]），按节点与时间广播；兼容旧统计量的 [N,F] 形状。
    log10 变换的目标需要先反变换。
    """
    v = v * std[:, None] + mean[:, None]
    if transform == 'log10':
        v = np.power(10.0, v) - eps
    return v


def evaluate(model, Test, y_mean, y_std, site_names, num_nodes, Target_Name,
             saveFolder, device, return_semantic_attn=False,
             target_transform=None, target_eps=0.01, site_mask=None,
             q_test=None, derive_flux=False, eval_block=None):
    """测试集评估。

    - 多任务时 Target_Name 有两个元素（浓度、通量），逐个出指标与文件
    - target_transform='log10' 时自动反变换回物理量纲
    - site_mask 为 False 的站点（低流量内部节点）不参与统计
    - eval_block: 若设为 12，则测试集按 12 个月（整年）分块分别冷启动前向再拼接
                  （用于按自然年抽块的划分，避免状态跨年传递）
    """
    model.eval()
    model_name = model.__class__.__name__

    runFile = os.path.join(saveFolder, f'{model_name}_perform.csv') if saveFolder else None
    rf = open(runFile, 'w') if runFile else None

    y_trueL = [Test[t]['water'].y for t in range(len(Test))]

    class _SubSeq:
        def __init__(self, base, start, length):
            self.base, self.start, self.length = base, start, length

        def __len__(self):
            return self.length

        def __getitem__(self, i):
            return self.base[self.start + i]

    if eval_block and eval_block > 1:
        blocks = [(s0, min(eval_block, len(Test) - s0)) for s0 in range(0, len(Test), eval_block)]
    else:
        blocks = [(0, len(Test))]

    all_semantic_weights = []
    outs = []
    with torch.no_grad():
        for s0, n0 in blocks:
            part = Test if len(blocks) == 1 else _SubSeq(Test, s0, n0)
            if return_semantic_attn:
                out_i, semantic_attn = model(part, return_attention=True)
                all_semantic_weights.append(semantic_attn)
            else:
                out_i = model(part)
            outs.append(out_i)
    output = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)

    output = output.detach().cpu().numpy()
    y_true = torch.stack(y_trueL, dim=1).numpy()

    # 目标统计量：全局 [1,1,F]（兼容旧统计量的 [N,1,F] 形状）；统一成 [A,F] 再按节点广播
    mean_arr = np.asarray(y_mean, dtype=np.float64)
    std_arr = np.asarray(y_std, dtype=np.float64)
    if mean_arr.ndim == 1:
        mean_arr = mean_arr.reshape(1, -1)
        std_arr = std_arr.reshape(1, -1)
    else:
        mean_arr = mean_arr.reshape(mean_arr.shape[0], -1)
        std_arr = std_arr.reshape(std_arr.shape[0], -1)
    _mask_all = None if site_mask is None else np.asarray(site_mask, dtype=bool)

    output_df, true_df = {}, {}
    for i, var_name in enumerate(Target_Name):
        print(f"\n--- 评估预测变量: {var_name} ---")
        if _mask_all is None:
            keep = np.ones(len(site_names), dtype=bool)
        elif _mask_all.ndim == 2:                    # [N, F] 逐目标掩码
            keep = _mask_all[:, min(i, _mask_all.shape[1] - 1)]
        else:                                        # [N] 共用掩码
            keep = _mask_all
        obs_raw = y_true[:, :, i]
        obs_inv = _inverse(obs_raw, mean_arr[:, i], std_arr[:, i], target_transform, target_eps)

        if derive_flux and i > 0 and q_test is not None:
            # 物理构造：通量 = 浓度预测 × 实测流量（模型只输出浓度）
            c_phys = _inverse(output[:, :, 0], mean_arr[:, 0], std_arr[:, 0],
                              target_transform, target_eps)
            pred_inv = c_phys * np.asarray(q_test, dtype=np.float64)
        else:
            pred_raw = output[:, :, i] if i < output.shape[-1] else output[:, :, 0]
            pred_inv = _inverse(pred_raw, mean_arr[:, i], std_arr[:, i],
                                target_transform, target_eps)

        df_pred = pd.DataFrame(pred_inv.T, columns=site_names)
        df_obs = pd.DataFrame(obs_inv.T, columns=site_names)
        output_df[var_name] = df_pred
        true_df[var_name] = df_obs

        if saveFolder:
            df_pred.to_csv(os.path.join(saveFolder, f'Evaluate_{model_name}_{var_name}.csv'),
                           index=False)
            df_obs.to_csv(os.path.join(saveFolder, f'Obs_{model_name}_{var_name}.csv'),
                          index=False)

        stats_sites = []
        all_obs, all_pred = [], []
        for j, site in enumerate(site_names):
            if not keep[j]:
                continue
            o = df_obs[site].values
            p = df_pred[site].values
            all_obs.append(o)
            all_pred.append(p)

            log = (f'Variable:{var_name}, Site:{site}, NSE:{NSE(p, o):.3f}, '
                   f'R2:{R2(p, o):.3f}, KGE:{KGE(p, o)[0]:.3f}, '
                   f'MAE:{MAE(p, o):.3f}, RMSE:{RMSE(p, o):.3f}')
            print(log)
            if rf:
                rf.write(log + '\n')
            stats_sites.append((NSE(p, o), R2(p, o)))

        if all_obs:
            o = np.concatenate(all_obs)
            p = np.concatenate(all_pred)
            log = (f'Variable:{var_name}, == OVERALL(pooled) ==, NSE:{NSE(p, o):.3f}, '
                   f'R2:{R2(p, o):.3f}, KGE:{KGE(p, o)[0]:.3f}, '
                   f'MAE:{MAE(p, o):.3f}, RMSE:{RMSE(p, o):.3f}')
            print(log)
            if rf:
                rf.write(log + '\n')

        if stats_sites:
            arr = np.asarray(stats_sites, dtype=float)
            nse_v, r2_v = arr[:, 0], arr[:, 1]
            m = ~np.isnan(nse_v)
            nse_v, r2_v = nse_v[m], r2_v[m]
            if nse_v.size:
                # 论文口径：NSE 为主指标，good 阈值 0.5（浓度）/ 0.7（通量）
                log = (f'Variable:{var_name}, == SITE-LEVEL ==, '
                       f'NSE_median:{np.median(nse_v):.3f}, NSE_mean:{nse_v.mean():.3f}, '
                       f'NSE<0:{(nse_v < 0).mean():.1%}, NSE>=0.5:{(nse_v >= 0.5).mean():.1%}, '
                       f'R2_median:{np.median(r2_v):.3f}, n_site:{nse_v.size}')
                print(log)
                if rf:
                    rf.write(log + '\n')

    if rf:
        rf.close()
    if return_semantic_attn:
        np.save("all_attn.npy", all_semantic_weights)
        return output_df, true_df, all_semantic_weights
    return output_df, true_df
