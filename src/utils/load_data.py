"""数据加载模块。

统一约定（所有数据都已对齐到同一条时间轴）：

  water 节点：动态特征 [时间步, 河段数] -> [河段数, T, F_dyn]
              静态特征 [河段数, F_static] -> 沿时间轴广播成 [河段数, T, F_static]
              时间特征（年份趋势 + 月份周期）
  city  节点：社会经济数据全部为时间序列 [时间步, 城市数] -> [城市数, T, F_city]
              城市节点不再有静态输入
  边     ：静态特征 [E, F] -> 沿时间轴广播成 [E, T, F]
              当前 use_edge_attr=false，只加载并校验，不进入模型
  目标   ：可多任务（浓度 + 通量），按 target_transform 做 log10 压偏态
"""

import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.utils import to_undirected

from src.utils.utils import load_timeseries, load_static

# 边类型统一定义，避免各处硬编码字符串拼错
EDGE_WATER = ('water', 'flows_to', 'water')
EDGE_CITY_WATER = ('city', 'impact', 'water')
EDGE_CITY_CITY = ('city', 'impact', 'city')


def _log10(arr, eps):
    """log10(v + eps)，用于压制正偏态（浓度、通量、流量）。"""
    return np.log10(np.maximum(arr, 0.0) + eps)


def load_time_features(dates, num_nodes, date_length, which=('year', 'month_cycle')):
    """构造时间特征，按 which 选择要启用的项：[节点, 时间步, K]。

    year        : 归一化年份（线性趋势，管理措施等的代理）
    month_cycle : 月份 sin/cos（季节）
    同一时刻所有节点共享同一组时间特征。which 为空时返回 (None, [])。
    """
    which = set(which or [])
    years = np.asarray([d.year for d in dates], dtype=np.float32)
    months = np.asarray([d.month for d in dates], dtype=np.float32)

    cols, names = [], []
    if 'year' in which:
        span = max(float(years.max() - years.min()), 1.0)
        cols.append((years - years.min()) / span)                  # 0~1
        names.append('t_year')
    if 'month_cycle' in which:
        ang = 2.0 * np.pi * (months - 1.0) / 12.0
        cols += [np.sin(ang), np.cos(ang)]
        names += ['t_mon_sin', 't_mon_cos']
    if not cols:
        return None, []
    feats = np.stack(cols, axis=1)[np.newaxis, :, :].repeat(num_nodes, axis=0)
    assert feats.shape[1] == date_length
    return feats.astype(np.float32), names


# --------------------------------------------------------------------------- #
# 水质节点
# --------------------------------------------------------------------------- #
def load_water_data(cfg, date_length, num_water_nodes=None, node_order=None, dates=None):
    """加载水质节点的动态特征、静态特征、时间特征和标签。

    列顺序：[静态特征..., 动态特征(log10 可选)..., 时间特征..., 目标滞后项...]

    node_order: 河段节点（COMID）的标准顺序，所有时序文件按列名重排到该顺序。
    target_lag > 0 时，把目标变量前 k 步的观测值作为输入通道拼进来。
    """
    wq_x_all = cfg.get("wq_x") or {}
    ws_x = cfg.get("ws_x") or {}
    wq_y = cfg.get("wq_y") or {}
    # input_exclude：这些变量不作为"输入特征"，但仍保留在 wq_x 里供下游使用
    # （例如 DIS 被排除后，低流量掩码和通量构造仍然需要它）
    exclude = set(cfg.get("input_exclude", []) or [])
    wq_x = {k: v for k, v in wq_x_all.items() if k not in exclude}
    if not wq_x:
        raise ValueError("config 中 wq_x 为空，至少需要一个动态输入文件")

    x_d = load_timeseries(wq_x, date_length, num_nodes=num_water_nodes,
                          node_order=node_order, tag="水质动态")

    # 选定特征做 log10，压缩量级跨度（DIS 从 0.5 到 8700 m³/s）
    log_inputs = list(cfg.get("log10_inputs", []) or [])
    if log_inputs:
        names = list(wq_x.keys())
        for name in log_inputs:
            if name not in names:
                continue
            x_d[:, :, names.index(name)] = _log10(x_d[:, :, names.index(name)], 0.01)

    x_s = (load_static(ws_x, date_length, num_nodes=num_water_nodes, tag="水质静态",
                       exclude=cfg.get("static_exclude", []) or [])
           if ws_x else None)
    parts = [p for p in (x_s, x_d) if p is not None]
    feature_names = list(ws_x.keys()) + list(wq_x.keys())   # 仅用于打印分组，静态通道数见下一行

    # ---- 时间特征 ----
    time_feats = list(cfg.get("time_features", []) or [])
    if time_feats:
        if dates is None:
            raise ValueError("启用 time_features 时必须传入时间轴 dates")
        t_feat, t_names = load_time_features(dates, x_d.shape[0], date_length, which=time_feats)
        if t_feat is not None:
            parts.append(t_feat)
            feature_names += t_names

    x = np.concatenate(parts, axis=2)

    # ---- 前期累积特征：替代"历史浓度"提供的记忆 ----
    # 对水/能量通量做 w 个月滑动累积（等价于"过去 w 个月来了多少水"），
    # 这是水文学里替代自回归信息的标准做法，且完全不使用任何水质观测。
    roll_windows = list(cfg.get("rolling_windows", []) or [])
    roll_vars = list(cfg.get("rolling_vars", []) or [])
    if roll_windows and roll_vars:
        dyn_names = list(wq_x.keys())
        roll_feats = []
        for var in roll_vars:
            if var not in dyn_names:
                continue
            base = x_d[:, :, dyn_names.index(var)]           # [N, T]（已按需 log10）
            for w in roll_windows:
                pad = np.concatenate([np.repeat(base[:, :1], w - 1, axis=1), base], axis=1)
                roll = np.lib.stride_tricks.sliding_window_view(pad, w, axis=1).sum(-1)
                roll_feats.append(roll[:, :, np.newaxis])
                feature_names.append(f'{var}_sum{w}')
        if roll_feats:
            x = np.concatenate([x] + roll_feats, axis=2)

    # ---- 目标（可多任务，先 log10 压偏态）----
    y = load_timeseries(wq_y, date_length, num_nodes=num_water_nodes,
                        node_order=node_order, tag="预测目标")
    target_transform = str(cfg.get("target_transform", "none")).lower()
    target_eps = float(cfg.get("target_eps", 0.01))
    if target_transform == "log10":
        y = _log10(y, target_eps)

    # ---- 目标滞后项：y_{t-k} 作为输入 ----
    # target_lag 可以是标量（所有目标同阶）或按目标名分别指定，如 {TN: 1, TN_FLUX: 0}
    lag_cfg = cfg.get("target_lag", 0)
    y_names = list(wq_y.keys())
    if isinstance(lag_cfg, dict):
        lag_map = {n: int(lag_cfg.get(n, 0) or 0) for n in y_names}
    else:
        k = int(lag_cfg or 0)
        lag_map = {n: k for n in y_names}

    lag_feats = []
    for idx, name in enumerate(y_names):
        for step in range(1, lag_map[name] + 1):
            # 前 step 步没有历史，用序列首值补齐（只影响开头几步）
            shifted = np.concatenate(
                [np.repeat(y[:, :1, idx:idx + 1], step, axis=1), y[:, :-step, idx:idx + 1]],
                axis=1)
            lag_feats.append(shifted)
            feature_names.append(f'{name}_lag{step}')
    if lag_feats:
        x = np.concatenate([x] + lag_feats, axis=2)

    total_lag = sum(lag_map.values())

    print(f"  水质节点: {x.shape[-1]} 维输入, 节点 {x.shape[0]}, 时间步 {x.shape[1]}")
    print(f"  特征通道: {feature_names}")
    print(f"  预测目标: {list(wq_y.keys())} (transform={target_transform})")
    print(f"  log10 输入: {[x for x in log_inputs if x in wq_x] or '无'}")
    if exclude:
        print(f"  已排除的输入（仅作下游用途）: {sorted(exclude)}")
    print(f"  目标滞后: {lag_map} (共 {total_lag} 阶)")

    X_water = torch.tensor(x, dtype=torch.float32)
    Y_water = torch.tensor(y, dtype=torch.float32)
    static_dim = 0 if x_s is None else x_s.shape[-1]
    return X_water, Y_water, static_dim


def load_discharge(cfg, date_length, num_water_nodes=None, node_order=None):
    """单独读取原始流量 [N, T]（不做任何变换）。

    用途：① 低流量节点掩码；② 多任务一致性约束 log10(flux)=log10(C)+log10(Q)。
    """
    wq_x = cfg.get("wq_x") or {}
    # DIS 不作为输入特征时，可由 mask_q_file 单独提供（只用于低流量掩码计算）
    dis_path = wq_x.get('DIS') or cfg.get('mask_q_file')
    if not dis_path or not os.path.exists(dis_path):
        print("  无可用 DIS 文件：跳过流量加载（低流量掩码读 data/dataset/site_mask.csv）")
        return None
    q = load_timeseries({'DIS': dis_path}, date_length,
                        num_nodes=num_water_nodes, node_order=node_order, tag="流量")
    print(f"  流量加载（仅用于掩码）: {os.path.basename(dis_path)}")
    return torch.tensor(q[:, :, 0], dtype=torch.float32)


# --------------------------------------------------------------------------- #
# 城市节点（社会经济，全部为时间序列）
# --------------------------------------------------------------------------- #
def load_se_data(cfg, num_cities, date_length, city_order=None):
    """加载城市节点的时间序列特征。

    多文件按 config 中的顺序拼接为特征通道，返回 [城市数, 时间步, 特征数]。

    注：原实现里按年份读取的静态属性（input_c_2021.csv 等）已废弃，
    城市节点现有输入全部是时序，故不再返回静态张量。
    """
    se_x = cfg.get("se_x") or {}
    if not se_x:
        # 允许关闭城市节点输入（做"无社会经济信息"对照）：给一个全零占位通道
        print(f"  城市节点: se_x 为空 -> 使用零占位输入 (1 维), 城市 {num_cities}, 时间步 {date_length}")
        return torch.zeros(num_cities, date_length, 1, dtype=torch.float32)

    c_dyn = load_timeseries(se_x, date_length, num_nodes=num_cities,
                            node_order=city_order, tag="城市时序")
    print(f"  城市节点: 时序 {c_dyn.shape[-1]} 维 ({list(se_x.keys())}), "
          f"城市 {c_dyn.shape[0]}, 时间步 {c_dyn.shape[1]}")
    return torch.tensor(c_dyn, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# 边：拓扑 + 静态边特征（预留）
# --------------------------------------------------------------------------- #
def load_edge_index(path, is_undirected=False):
    """读取边表，返回 [2, E] 的 edge_index。

    按列名 src / dst 取列（water2water.csv 的列顺序是 EID, src, dst，
    用前两列会错把 EID 当成源节点）；无列名时才退回按前两列读取。
    """
    df = pd.read_csv(path, encoding='utf-8-sig')
    lower = {str(c).strip().lower(): c for c in df.columns}
    if 'src' in lower and 'dst' in lower:
        edges = df[[lower['src'], lower['dst']]].to_numpy()
    else:
        edges = df.iloc[:, :2].to_numpy()

    edge_index = torch.tensor(edges.T, dtype=torch.long)
    if is_undirected:
        edge_index = to_undirected(edge_index)
    return edge_index


def build_edge_index_dict(dir_edges):
    """根据 info_config 构建各关系的 edge_index，未配置文件的关系自动跳过。"""
    print("开始加载图的边信息 (拓扑结构)...")
    edge_index_dict = {}
    specs = [
        (EDGE_WATER, dir_edges.get("water_to_water"), False),
        (EDGE_CITY_WATER, dir_edges.get("city_to_water"), False),
        (EDGE_CITY_CITY, dir_edges.get("city_to_city"), True),
    ]
    for edge_type, path, undirected in specs:
        if not path:
            print(f"  关系 {edge_type} 未配置边文件，跳过")
            continue
        if not os.path.exists(path):
            raise FileNotFoundError(f"关系 {edge_type} 的边文件不存在: {path}")
        edge_index_dict[edge_type] = load_edge_index(path, is_undirected=undirected)

    for edge_type, tensor in edge_index_dict.items():
        print(f"  关系 {edge_type} 加载完成: 边数量 = {tensor.shape[1]}")
    return edge_index_dict


def check_edge_range(edge_index_dict, num_water_nodes, num_cities):
    """校验边索引不越界（错位取列这类问题会被这里挡住）。"""
    limits = {'water': num_water_nodes, 'city': num_cities}
    for edge_type, edge_index in edge_index_dict.items():
        src_type, _, dst_type = edge_type
        for row, node_type in ((0, src_type), (1, dst_type)):
            if edge_index.numel() == 0:
                continue
            max_idx = int(edge_index[row].max())
            limit = limits.get(node_type)
            if limit is not None and max_idx >= limit:
                raise ValueError(
                    f"边 {edge_type} 的节点索引最大值 {max_idx} 超出 {node_type} 节点数 {limit}，"
                    f"请检查边表的 src/dst 列")


def load_static_edge_features(edge_cfg, edge_index_dict, date_length):
    """读取静态边特征（本函数即为后续边特征的接入点）。

    config 结构：
        static_edge_features:
          - edge_type: [cit_, relation, dst]
            path: 文件路径或 null
            columns: [列名...] 或 null（用全部列）

    返回 {edge_type: Tensor[E, T, F]}，F 为边特征维数。
    行数必须与边数一致；若边被 to_undirected 复制成双向，允许行数为 E/2 并自动镜像。
    """
    specs = (edge_cfg or {}).get("static_edge_features") or []
    edge_attr = {}
    for spec in specs:
        edge_type = tuple(spec.get("edge_type") or ())
        path = spec.get("path")
        if not path:
            print(f"  [边特征] {edge_type} 未配置文件，留空（模型侧使用占位常量）")
            continue
        if not os.path.exists(path):
            raise FileNotFoundError(f"边特征文件不存在: {path}")
        if edge_type not in edge_index_dict:
            print(f"  [边特征] {edge_type} 不在图中（缺拓扑），跳过 {path}")
            continue

        df = pd.read_csv(path, encoding='utf-8-sig')
        columns = spec.get("columns")
        if columns:
            missing = [c for c in columns if c not in df.columns]
            if missing:
                raise ValueError(f"边特征文件 {path} 缺少列 {missing}，实际列 {list(df.columns)}")
            df = df[columns]
        feat = df.to_numpy(dtype=np.float32)

        num_edges = edge_index_dict[edge_type].size(1)
        if feat.shape[0] == num_edges:
            pass
        elif feat.shape[0] * 2 == num_edges:
            # to_undirected 在原边之后追加了反向边，这里按同样顺序镜像一份
            feat = np.concatenate([feat, feat], axis=0)
        else:
            raise ValueError(
                f"边特征 {edge_type} 行数 {feat.shape[0]} 与边数 {num_edges} 不匹配: {path}")

        tensor = torch.from_numpy(feat)[:, None, :].expand(-1, date_length, -1).float()
        edge_attr[edge_type] = tensor
        print(f"  [边特征] {edge_type} <- {os.path.basename(path)}: "
              f"静态 {feat.shape[1]} 维 × {feat.shape[0]} 条边，已广播到 {date_length} 步")
    return edge_attr


def build_placeholder_edge_attr(edge_index_dict, date_length):
    """为每条边生成占位常量 [E, T, 1]。

    模型里的 EA-HGT 层对每种边都要读 edge_attr，未接入真实边特征时用常量占位，
    归一化后恒为 0，相当于不提供边信息。
    """
    return {
        edge_type: torch.ones(edge_index.shape[1], date_length, 1, dtype=torch.float32)
        for edge_type, edge_index in edge_index_dict.items()
    }


def load_ea_data(edge_cfg, edge_index_dict, date_length):
    """加载边特征，并按开关决定是否接入模型。

    Returns
    -------
    edge_attr_used : dict
        真正传进数据集/模型的张量（关闭时为占位常量）
    edge_attr_raw : dict
        从文件读到的真实静态边特征，留待后续做边感知训练时使用
    """
    print("开始加载边特征 (静态)...")
    edge_cfg = edge_cfg or {}
    edge_attr_raw = load_static_edge_features(edge_cfg, edge_index_dict, date_length)

    if bool(edge_cfg.get("use_edge_attr", False)):
        edge_attr_used = {}
        for edge_type, edge_index in edge_index_dict.items():
            if edge_type in edge_attr_raw:
                edge_attr_used[edge_type] = edge_attr_raw[edge_type]
            else:
                edge_attr_used[edge_type] = torch.ones(
                    edge_index.shape[1], date_length, 1, dtype=torch.float32)
        print("  use_edge_attr=true -> 静态边特征已接入模型")
    else:
        edge_attr_used = build_placeholder_edge_attr(edge_index_dict, date_length)
        print("  use_edge_attr=false -> 边特征仅加载校验，模型侧使用占位常量")

    return edge_attr_used, edge_attr_raw


# --------------------------------------------------------------------------- #
# 站点信息 / 时间轴
# --------------------------------------------------------------------------- #
def load_timeSeries(cfg):
    """构建时间轴。

    优先用 info_config.Date_Range 指定的日期文件；没有文件时按 time_config
    的 start / end / freq 生成（本项目：2000-01 ~ 2023-12 逐月，共 288 步）。
    """
    info_cfg = cfg.get("info_config") or {}
    date_path = info_cfg.get("Date_Range")
    if date_path and os.path.exists(date_path):
        Date_Range = pd.read_csv(date_path, encoding='utf-8-sig')
        start_date = Date_Range['start'].min()
        end_date = Date_Range['end'].max()
        freq = (cfg.get("time_config") or {}).get("freq", "MS")
    else:
        time_cfg = cfg.get("time_config") or {}
        start_date, end_date = time_cfg.get("start"), time_cfg.get("end")
        freq = time_cfg.get("freq", "MS")
        if not start_date or not end_date:
            raise ValueError(
                "缺少时间轴：info_config.Date_Range 文件不存在，且 time_config 未给出 start/end")

    full_date_range = pd.date_range(start=start_date, end=end_date, freq=freq)
    date_length = len(full_date_range)
    print(f"时间轴: {full_date_range[0].date()} ~ {full_date_range[-1].date()} "
          f"(freq={freq}), 共 {date_length} 步")
    return full_date_range, date_length


def _read_points(path):
    try:
        return pd.read_csv(path, encoding='gbk')
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding='utf-8-sig')


def _name_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return df.columns[0]


def load_node_order(cfg):
    """返回 (河段顺序, 城市顺序)，即 waterPoints / cityPoints 的节点名顺序。

    所有时序 CSV 都会按列名重排到这个顺序，边表里的 0..N-1 索引也是相对它而言，
    这样特征、标签、边、站点名四者才对得齐。
    """
    info_cfg = cfg.get("info_config") or {}
    wp = _read_points(info_cfg['water_points'])
    cp = _read_points(info_cfg['city_points'])
    wcol = _name_column(wp, ['COMID', 'FID', 'P_nm'])
    ccol = _name_column(cp, ['name', 'P_nm', 'adcode', 'OID'])
    water_order = [str(v).strip() for v in wp[wcol].tolist()]
    city_order = [str(v).strip() for v in cp[ccol].tolist()]
    return water_order, city_order


def load_siteInfo(cfg):
    """读取河流/城市节点名称与数量。"""
    water_order, city_order = load_node_order(cfg)
    water_nm = np.array(water_order)
    city_nm = np.array(city_order)
    num_cities = len(city_nm)
    num_water_nodes = len(water_nm)
    print(f"节点: 河段 {num_water_nodes} 个, 城市 {num_cities} 个")

    return water_nm, city_nm, num_cities, num_water_nodes


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def load_data(cfg, full_date_range, date_length, num_cities, num_water_nodes=None):
    """加载全部数据，返回 dict（字段多了以后比位置参数更清楚）。

    Returns
    -------
    dict:
        X            [Nw, T, Fw]  水质节点输入（已按需 log10）
        Y            [Nw, T, Fy]  目标（多任务时为 [浓度, 通量]，已按需 log10）
        X_city       [Nc, T, Fc]  城市节点时序输入
        edge_attr     dict        送入模型的边特征（当前为占位常量）
        edge_attr_raw dict        加载到的真实静态边特征（尚未接入模型）
        edge_index    dict        各关系的 edge_index
        Q            [Nw, T]      原始流量（m³/s，未变换）
        target_names list[str]    目标通道名，与 Y 的最后一维一一对应
    """
    print("\n================ 加载数据 ================")
    if num_water_nodes is None:
        first_path = next(iter((cfg.get("wq_x") or {}).values()))
        num_water_nodes = pd.read_csv(first_path, encoding='utf-8-sig').shape[1]

    # 节点标准顺序：特征、标签、边索引、站点名都按它对齐
    water_order, city_order = load_node_order(cfg)

    X, Y, static_dim = load_water_data(cfg, date_length, num_water_nodes,
                                       node_order=water_order, dates=full_date_range)
    X_city = load_se_data(cfg, num_cities, date_length, city_order=city_order)
    Q = load_discharge(cfg, date_length, num_water_nodes, node_order=water_order)

    edge_index_dict = build_edge_index_dict(cfg.get("info_config") or {})
    check_edge_range(edge_index_dict, num_water_nodes, num_cities)

    edge_attr_dict, edge_attr_raw = load_ea_data(
        cfg.get("ea_config"), edge_index_dict, date_length)
    print("=========================================\n")

    return dict(X=X, Y=Y, X_city=X_city, static_dim=static_dim,
                edge_attr=edge_attr_dict, edge_attr_raw=edge_attr_raw,
                edge_index=edge_index_dict, Q=Q,
                target_names=list((cfg.get("wq_y") or {}).keys()))
