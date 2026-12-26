"""按时间切分数据集 + 归一化。

归一化统计量只用训练段计算，避免泄漏；边的特征也一并处理，
便于后续把静态边特征接进模型时不用再改这里。
所有节点特征与预测目标统一采用全局标准化（所有站点共用一组统计量）。
"""

import json
import os

import numpy as np
import torch


NODE_FIELDS = ('x', 'y', 'x_city')


def _mean_std(value, train_sel, scope='train'):
    """求标准化统计量（全局：在节点 × 时间上共用一组均值/方差）。

    scope='train': 只用训练时间步计算；train_sel 可以是 slice 或时间索引数组（支持按年份抽块）
    scope='all'  : 用全部时间步计算（全局统计量，会用到验证/测试期的分布信息）
    """
    train_part = value if scope == 'all' else value[:, train_sel, :]
    mean = train_part.mean(dim=(0, 1), keepdim=True)
    std = train_part.std(dim=(0, 1), keepdim=True) + 1e-8
    return mean, std


def _edge_key(edge_type):
    return '__'.join(edge_type)


def _to_jsonable(obj):
    """递归把 tensor / ndarray / numpy 标量转成可直接 json.dump 的结构。"""
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def split_dataset(window_input, stats_path=None, extra_stats=None, norm_scope='train',
                  split_idx=None):
    """切分并归一化。

    window_input = (X, Y, X_city, edge_attr_dict, DATE_LENGTH, TRAIN_END, VAL_END)
    split_idx: 必填，{'train': 时间索引数组, 'val': ..., 'test': ...}，
               按这些索引取时间步（可非连续，如按完整自然年抽块）。
    extra_stats: 额外写进 train_stats.json 的内容（如站点掩码、阈值），便于复现
    """
    X, Y, X_city, edge_attr_dict, DATE_LENGTH, TRAIN_END, VAL_END = window_input
    if split_idx is None:
        raise ValueError("split_idx 必填：当前仅支持按指定年份索引切分（year_block）")
    train_idx = np.asarray(split_idx['train'])
    val_idx = np.asarray(split_idx['val'])
    test_idx = np.asarray(split_idx['test'])
    split_idx = {'train': train_idx, 'val': val_idx, 'test': test_idx}
    train_sel = train_idx

    fields = {'x': X, 'y': Y, 'x_city': X_city}

    # ---- 节点特征与目标：训练段全局统计量（所有站点共用）----
    train_stats, normal = {}, {}
    for name, value in fields.items():
        mean, std = _mean_std(value, train_sel, scope=norm_scope)
        train_stats[f'{name}_mean'] = mean
        train_stats[f'{name}_std'] = std
        normal[name] = (value - mean) / std

    # ---- 边特征：逐关系、用训练段统计量（当前为占位常量，归一化后恒为 0）----
    edge_normal = {}
    train_stats['edge'] = {}
    for edge_type, value in (edge_attr_dict or {}).items():
        key = _edge_key(edge_type)
        mean, std = _mean_std(value, train_sel, scope=norm_scope)
        tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
        mean = mean.to(tensor.dtype)
        std = std.to(tensor.dtype)
        train_stats['edge'][key] = {
            'edge_type': list(edge_type), 'mean': mean, 'std': std}
        edge_normal[edge_type] = (tensor - mean) / std

    # ---- 按时间切分（索引数组，允许非连续，如按完整自然年抽块）----
    data_splits = {}
    for split, idx in split_idx.items():
        for name, value in normal.items():
            data_splits[f'{split}_{name}'] = value[:, idx, :]
        data_splits[f'{split}_edge'] = {
            edge_type: value[:, idx, :] for edge_type, value in edge_normal.items()}

    if stats_path:
        merged = dict(train_stats)
        if extra_stats:
            merged.update(extra_stats)
        save_train_stats(merged, stats_path)

    return data_splits, train_stats


def save_train_stats(train_stats, save_path):
    """保存训练统计量（反归一化、后续全序列评估都要用）。"""
    folder = os.path.dirname(save_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(_to_jsonable(train_stats), f, indent=4)
    print(f"训练统计量已保存到: {save_path}")


def get_windows(window_input, cfg=None, stats_path=None, extra_stats=None, split_idx=None):
    """对外入口：切分 + 归一化。split_idx 见 split_dataset。"""
    if stats_path is None:
        stats_path = os.path.join('data', 'dataset', 'train_stats.json')
    norm_scope = 'train'
    if cfg is not None:
        norm_scope = str(cfg.get('norm_scope', 'train') or 'train').lower()
    return split_dataset(window_input, stats_path=stats_path, extra_stats=extra_stats,
                         norm_scope=norm_scope, split_idx=split_idx)
