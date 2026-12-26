import pandas as pd
import numpy as np
import torch
import random
from src.models import c2w_gat
from src.utils import crit
import os
import shutil
import time


MODEL_FACTORY = {
    "C2WGATModel": c2w_gat.C2WGATModel,
}
LOSS_FACTORY = {
    "MSE": crit.MSELoss,
    "MAE": crit.MAELoss,
    "RMSE": crit.RMSELoss,
    "Huber": crit.HuberLoss,
    "MixLoss": crit.MixLoss,
}


def set_seeds(seed_value):
    """Set seeds for reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    torch.cuda.manual_seed(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def set_device():
    """Set device for training."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
def set_model(model_name):
    """Set model."""
    model = MODEL_FACTORY[model_name]
    return model
def set_loss(loss_name):
    """Set loss function. 需要额外参数的损失（如 FluxConsistency）由 main 自行构造。"""
    if loss_name not in LOSS_FACTORY:
        print(f"[loss] {loss_name} 需要额外参数，由 main 构造")
        return None
    loss = LOSS_FACTORY[loss_name]
    return loss

def set_all(cfg):
    DEVICE = set_device()
    model = set_model(cfg.get("train_config")['model'])
    Loss = set_loss(cfg.get("train_config")['loss_fun'])
    DIR_MODEL = "%s_H%d" % (
        cfg.get("train_config")['model'],
        cfg.get("train_config")['hidden'],)
    tag = str(cfg.get("train_config", {}).get('tag', '') or '')
    if tag:
        DIR_MODEL = f"{DIR_MODEL}_{tag}"
    OUTPUT_DIR = cfg.get("output_dir")
    check_folder(OUTPUT_DIR)
    DIR_OUTPUT = os.path.join(OUTPUT_DIR, DIR_MODEL)
    check_folder(DIR_OUTPUT)
    VIS_FOLDER = os.path.join(DIR_OUTPUT, 'visualization')
    check_folder(VIS_FOLDER)
    return model,Loss,DEVICE,DIR_MODEL,DIR_OUTPUT,VIS_FOLDER


def load_timeseries(dict_data, date_length, num_nodes=None, node_order=None, tag="时序"):
    """加载动态时序输入。

    每个文件 shape = [时间步, 节点数]，读出后转成 [节点数, 时间步, 1]，
    再按文件顺序拼接特征通道，返回 [节点数, 时间步, 特征数]。

    Parameters
    ----------
    dict_data : dict
        {特征名: 文件路径}
    date_length : int
        期望的时间步数（由时间轴给出）
    num_nodes : int, optional
        期望的节点数，给定时做校验
    node_order : list[str], optional
        节点名（如 COMID）的标准顺序。给定时按列名重排，
        避免不同文件的列序不一致导致的特征错配（本项目 input_X_DIS.csv 就是这种情况）
    tag : str
        报错信息里的标识（如 "水质动态"）
    """
    data_list = []
    for name, path in dict_data.items():
        # utf-8-sig 兼容导出文件带的 BOM，否则首列表头会多一个 \ufeff
        loaded_data = pd.read_csv(path, delimiter=",", encoding="utf-8-sig")
        n_time, n_node = loaded_data.shape
        if n_time != date_length:
            raise ValueError(
                f"{tag}特征 [{name}] 时间步数 {n_time} 与时间轴长度 {date_length} 不一致: {path}")
        if num_nodes is not None and n_node != num_nodes:
            raise ValueError(
                f"{tag}特征 [{name}] 节点数 {n_node} 与图节点数 {num_nodes} 不一致: {path}")
        if node_order is not None:
            loaded_data.columns = [str(c).strip().lstrip('\ufeff') for c in loaded_data.columns]
            missing = [c for c in node_order if c not in loaded_data.columns]
            if missing:
                raise ValueError(f"{tag}特征 [{name}] 缺少节点列 {missing[:5]}...: {path}")
            loaded_data = loaded_data[node_order]
        reshaped_data = loaded_data.to_numpy(dtype=np.float32).T[:, :, np.newaxis]
        data_list.append(reshaped_data)
    return np.concatenate(data_list, axis=2)


def load_static(dict_data, date_length, num_nodes=None, tag="静态", exclude=None):
    """加载静态输入（逐节点常量）。

    每个文件 shape = [节点数, 特征数]，多文件按列拼接后沿时间轴广播，
    返回 [节点数, 时间步, 总特征数]。
    exclude: 需要剔除的列名（例如去掉 dis_m3_* 这类流量属性）
    """
    exclude = set(exclude or [])
    mats = []
    for name, path in dict_data.items():
        loaded_data = pd.read_csv(path, delimiter=",", encoding="utf-8-sig")
        loaded_data.columns = [str(c).strip().lstrip('\ufeff') for c in loaded_data.columns]
        drop = [c for c in loaded_data.columns if c in exclude]
        if drop:
            loaded_data = loaded_data.drop(columns=drop)
        n_node, _ = loaded_data.shape
        if num_nodes is not None and n_node != num_nodes:
            raise ValueError(
                f"{tag}特征 [{name}] 行数 {n_node} 与图节点数 {num_nodes} 不一致: {path}")
        mats.append(loaded_data.to_numpy(dtype=np.float32))
    stacked = np.concatenate(mats, axis=1)                            # [N, F]
    return np.repeat(stacked[:, np.newaxis, :], date_length, axis=1)  # [N, T, F]

def load_attribute(dict_data):
    """Load data from constant attributes"""
    data_dict = {}
    for key,value in dict_data.items():
        data_dict[key] = np.loadtxt(value, delimiter=",", skiprows=1)
    return data_dict

def check_folder(folder):
    """确保输出目录存在。

    可视化目录每次运行前要"清空"，这里改成把旧目录归档成 <名字>_<时间戳>，
    不再直接 shutil.rmtree —— 删掉了就找不回来，而且某些环境会拦截批量删除。
    """
    contains_vis = any(keyword.lower() in folder.lower() for keyword in ['vis', 'visual', 'visualization'])
    if contains_vis and os.path.isdir(folder) and os.listdir(folder):
        stamp = time.strftime('%Y%m%d_%H%M%S')
        archived = f"{folder}_{stamp}"
        os.rename(folder, archived)
        print(f"旧可视化结果已归档: {archived}")
    os.makedirs(folder, exist_ok=True)
