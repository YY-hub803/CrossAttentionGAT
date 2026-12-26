# ==================== 目标变量设置（在此切换）====================
# "TN"      -> 浓度：自动加载 configs/config_CONC.yaml（H128, lr=0.002, steps=64）
# "TN_FLUX" -> 通量：自动加载 configs/config_FLUX.yaml（H64,  lr=0.0005, steps=32）
import os

TARGET_VARIABLE = "TN"
os.environ["MODELING_VARIABLE"] = TARGET_VARIABLE

import glob
import numpy as np
import pandas as pd
import torch
from src.utils import vis, crit
from src.train import train, test
from src.utils.get_set_loader import get_set
from src.utils.creat_window import get_windows
from src.utils.utils import set_seeds, set_all
from configs import config as cfg
from src.utils.load_data import load_data, load_siteInfo, load_timeSeries


set_seeds(cfg.get("train_config")["seed"])
trainModel, Loss, DEVICE, DIR_MODEL, DIR_OUTPUT, VIS_FOLDER = set_all(cfg)

# ---------------------Load Data------------------------
water_nm, city_nm, num_cities, num_water_nodes = load_siteInfo(cfg)
full_date_range, DATE_LENGTH = load_timeSeries(cfg)
data = load_data(cfg, full_date_range, DATE_LENGTH, num_cities, num_water_nodes)

X, Y, X_city = data['X'], data['Y'], data['X_city']
STATIC_DIM = int(data.get('static_dim', 0) or 0)
edge_attr_dict, edge_index_dict, Q = data['edge_attr'], data['edge_index'], data['Q']
Target_Name = data['target_names']

# ---------------------- 创建数据集 -------------------------
# 数据划分：固定按完整自然年抽块（year_block）
_years = np.array([d.year for d in full_date_range])
_te_years = list(cfg.get('test_years') or [2003, 2008, 2013, 2018, 2022])
_va_years = list(cfg.get('val_years') or [2005, 2011, 2016])
_te_years = [y for y in _te_years if int(y) not in _va_years]
_m_te = np.isin(_years, _te_years)
_m_va = np.isin(_years, _va_years)
_m_tr = ~(_m_te | _m_va)
SPLIT_IDX = {'train': np.where(_m_tr)[0], 'val': np.where(_m_va)[0], 'test': np.where(_m_te)[0]}
TRAIN_END, VAL_END = len(SPLIT_IDX['train']), len(SPLIT_IDX['val'])
test_date_range = full_date_range[SPLIT_IDX['test']]
print(f"划分方式: year_block | 测试年={_te_years} | 验证年={_va_years} | 其余为训练年 | "
      f"train={TRAIN_END} val={VAL_END} test={len(SPLIT_IDX['test'])} 个月")

# 低流量节点（河网内部、流量提不出来）掩码：按训练年平均流量 >= FLOW_THR 保留
FLOW_THR = float(cfg.get("low_flow_threshold", 0) or 0)
if FLOW_THR > 0:
    if Q is None:
        raise FileNotFoundError("缺少 input_X_DIS.csv（mask_q_file），无法计算低流量掩码")
    tr_sel = SPLIT_IDX['train']
    site_mask = Q[:, tr_sel].mean(dim=1) >= FLOW_THR
    pd.DataFrame({
        'site': [str(x) for x in water_nm],
        'keep': site_mask.numpy(),
    }).to_csv(os.path.join('data', 'dataset', 'site_mask.csv'), index=False, encoding='utf-8-sig')
else:
    site_mask = torch.ones(len(water_nm), dtype=torch.bool)
print(f"低流量掩码: 阈值 {FLOW_THR} m³/s, 保留 {int(site_mask.sum())}/{site_mask.numel()} 个河段")

window_input = (X, Y, X_city, edge_attr_dict, DATE_LENGTH, TRAIN_END, VAL_END)

data_splits, train_stats = get_windows(window_input, cfg, extra_stats={
    'site_mask': site_mask.numpy(),
    'low_flow_threshold': FLOW_THR,
    'target_names': Target_Name,
    'test_years': _te_years,
    'val_years': _va_years,
}, split_idx=SPLIT_IDX)

Train,Val,Test = get_set(data_splits, edge_index_dict)
# torch.save(Test,r'data\dataset\Test_dataset.pt')        # 保存Test数据集用于explain
# ---------------------------------------------------------

# ---------------------- 损失函数 -------------------------
FLUX_FROM_C = bool(cfg.get('flux_from_conc', False))
N_OUT = 1 if FLUX_FROM_C else len(Target_Name)

loss_name = cfg.get("train_config")['loss_fun']

# 逐目标掩码：默认所有目标都排除低流量节点 (site_mask)；
# loss_unmask_targets 里列出的目标通道改为全部站点参与（掩码全 True）
UNMASK = set(cfg.get('loss_unmask_targets', []) or [])
if UNMASK:
    ch_masks = [torch.ones_like(site_mask) if nm in UNMASK else site_mask for nm in Target_Name]
    loss_mask = torch.stack(ch_masks, dim=1)            # [N, F]
    print(f"逐目标掩码: 不掩码 {sorted(UNMASK)}（全 {len(site_mask)} 站参与） | 其余沿用 site_mask（{int(site_mask.sum())} 站）")
else:
    loss_mask = site_mask

if FLUX_FROM_C or N_OUT == 1:
    _lm = loss_mask[:, 0] if (loss_mask.ndim == 2 and loss_mask.shape[1] == 1) else loss_mask
    lossFun = crit.MaskedRMSELoss(mask=_lm)
elif loss_name == 'MaskedRMSE':
    lossFun = crit.MaskedRMSELoss(mask=loss_mask)
elif loss_name == 'FluxConsistency':
    lossFun = crit.FluxConsistencyLoss(
        train_stats['y_mean'], train_stats['y_std'],
        weight=cfg.get('consistency_weight', 0.1), mask=site_mask)
else:
    lossFun = Loss() if Loss is not None else crit.RMSELoss()
# ------------------------------------------------------------------

# ---------------------- 实例化模型 -------------------------
sample_data = Train[0]
metadata = sample_data.metadata()
water_dyn_feat = sample_data['water'].x.shape[-1]
city_dyn_feat = sample_data['city'].x_dyn.shape[-1]
edge_feat_dims = {}
for edge_type in sample_data.edge_types:
    if 'edge_attr' in sample_data[edge_type]:
        edge_feat_dims[edge_type] = sample_data[edge_type].edge_attr.shape[-1]
print(f"输入维度: water={water_dyn_feat} (其中静态 {STATIC_DIM}), city={city_dyn_feat}, "
      f"edge={ {k: v for k, v in edge_feat_dims.items()} }, "
      f"输出={N_OUT} 维, "
      f"站点嵌入={cfg.get('static_embed_dim', 0)} 维")


model = trainModel(
    water_dyn_feat=water_dyn_feat,
    city_dyn_feat=city_dyn_feat,
    num_heads=cfg.get("train_config")['num_heads'],
    hidden_size=cfg.get("train_config")['hidden'],
    output_size=N_OUT,
    num_layers=cfg.get("train_config")['num_layers'],
    drop_rate=cfg.get("train_config")['dropout'],
    metadata=metadata,
    edge_attr_dim=edge_feat_dims,
    edge_index_dict=edge_index_dict,
    static_feat_dim=STATIC_DIM,
    static_embed_dim=int(cfg.get('static_embed_dim', 0) or 0),
    site_calibration=bool(cfg.get('site_calibration', False)),
    gat_layers=int((cfg.get('train_config') or {}).get('gat_layers', 1) or 1),
    num_water_nodes=num_water_nodes,
    device=DEVICE)

print(f"模型参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
# ------------------------------------------------------------------

# ---------------------- 创建Loder并训练模型 -------------------------
if cfg.get("train_config")['train']:
    _tc = cfg.get("train_config") or {}
    best_model = train.train(
        model,Train, Val,lossFun,
        _tc['epochs'],
        _tc['lr'],
        DIR_OUTPUT,DEVICE,
        block_len=12,
        steps_per_epoch=int(_tc.get('steps_per_epoch', 12) or 12),
        patience=int(_tc.get('patience', 20) or 20))

# ------------------------------------------------------------------

# ---------------------- 加载模型用于评估 ----------------------------
model_raw = test.load_latest_model(DIR_OUTPUT)

EVAL_KW = dict(target_transform=str(cfg.get("target_transform", "none")).lower(),
               target_eps=float(cfg.get("target_eps", 0.01)),
               site_mask=loss_mask,
               q_test=(Q[:, SPLIT_IDX['test']].numpy() if Q is not None else None),
               derive_flux=FLUX_FROM_C,
               eval_block=12)

if cfg.get("train_config")['weights']:
    y_out,y_true,weights = test.evaluate(
        model_raw, Test,
        train_stats['y_mean'], train_stats['y_std'],
        water_nm,num_water_nodes,Target_Name,DIR_OUTPUT,DEVICE,
        return_semantic_attn=cfg.get("train_config")["weights"], **EVAL_KW)
else:
    y_out, y_true = test.evaluate(
        model_raw, Test,
        train_stats['y_mean'], train_stats['y_std'],
        water_nm,num_water_nodes,Target_Name,DIR_OUTPUT,DEVICE, **EVAL_KW)

# ------------------------------------------------------------------

# ---------------------- 可视化测试集的效果 ---------------------------

if 'y_out' in locals():
    print("------------------------ 生成可视化图表 ------------------------------")
    # 按 config 里的目标变量逐个出图，新增目标不用改这里
    for var_name in Target_Name:
        vis.vis_filled(y_true[var_name], y_out[var_name], test_date_range, VIS_FOLDER, var_name)
        print(f"已执行 {var_name} 的可视化，保存至 {VIS_FOLDER}")


# ------------------------------------------------------------------
