# 分站点积分梯度解释

每个模型的每个有效目标站生成一张叠加图。浅蓝条形表示特征贡献占比，彩色蜂群表示有符号 IG。图中合并所有来源，同一特征只排一次。表格保留目标站、本地和其他水站、城市进入河网的水站及各特征的明细。

## 运行

默认直接运行 [src/explain/main.py](main.py)。仅做分站点时将 `RUN_GLOBAL` 设为 `False`，保留 `RUN_LOCAL = True`。设置 `TIME_RANGE = 'test'` 解释测试集，或设置 `TIME_RANGE = 'full'` 解释完整时间序列。目标变量、站点选择及重绘设置见 [统一入口说明](README.md)。也可以在项目根目录沿用旧命令。

```bash
python -m pip install captum tqdm "matplotlib>=3.6"
python -m src.explain.local_ig --target TN
python -m src.explain.local_ig --target TN_FLUX
```

默认解释全部有效目标站。也可按 COMID 或从 0 开始的水站下标选择目标。下列两条命令分别演示两种选法。

```bash
python -m src.explain.local_ig --target TN --time-range full --comids 43093011 43090754
python -m src.explain.local_ig --target TN_FLUX --time-range test --sites 97 --no-plot
```

- 结果按模型保存到 `OutPut/IG解释/测试集/分站点解释/浓度/` 和 `OutPut/IG解释/测试集/分站点解释/通量/`。全时段将路径中的 `测试集` 换为 `完整时间序列`。其他步数先在 `OutPut/IG解释/` 下添加 `steps_步数/`。
- `原始IG结果/` 内是每个站点的 NPZ，`特征贡献叠加图/` 含 180 mm 宽的 600 dpi PNG 和 PDF。每个站点的文件名含模型变量和 COMID。
- 每个模型的汇总表按下表分目录保存。只处理部分站点时汇总表添加 `_selected` 标志，避免覆盖全站汇总。

可传入同一时间范围和模型的变量目录、原始 IG 目录或多个 NPZ，重绘或仅汇总。

```bash
python -m src.explain.local_results OutPut/IG解释/测试集/分站点解释/浓度/原始IG结果/TN_43093011_ig.npz
python -m src.explain.local_results OutPut/IG解释/测试集/分站点解释/通量 --no-plot
```

## 从特征追溯到来源站和城市

CSV 为 UTF-8 带 BOM，文件名前缀为 `TN_` 或 `TN_FLUX_`。各站汇总表都有 `target_idx`、`target_comid`、`target_lon` 和 `target_lat`。

| 变量下的子目录 | 文件后缀 | 每行表示 | 用途 |
| --- | --- | --- | --- |
| 蜂群图结果 | `beeswarm.csv` | 一个目标站、月份、输入位置和特征 | 每站独立的蜂群点，含特征值、正负 IG、节点名和来源站，城市点另有入口边编号 |
| 特征重要性排序结果 | `feature_ranking.csv` | 一个目标站的一个特征 | 27 个特征的统一排名和占比，与图中顺序一致 |
| 本地与其他站点贡献 | `local_vs_other.csv` | 一个目标站的一类来源 | `local` 为本地，`other` 为其他水站合计，分别统计内源、自然、人为、外源与合计 |
| 分点贡献地图数据 | `source_map.csv` | 一个目标站和一个来源水站 | 每个目标保留全部 118 个来源站，含本地和不可达站，可直接连接地图 |
| 来源站特征贡献 | `source_features.csv` | 一个目标站、一个可达来源站、一个特征 | 筛选 `is_local=True` 可获取本地特征明细，按组或特征汇总可复核地图与排名 |
| 城市入口贡献明细 | `city_entries.csv` | 一个目标站和一条城市进入水站的边 | 含城市名、城市下标、入口站、边编号、7 项人为特征占比及合计。原始边下标 `edge_row` 从 0 开始，`edge_id` 对应文件中的 EID |
| 完整性检验结果 | `completeness.csv` | 一个目标站的一个所选月份 | 相对零基线的预测差、有符号 IG 总和、积分完整性误差 |

**地图用法**　先按 `target_comid` 选一个目标站，再用 `source_lon` 和 `source_lat` 落点，或将 `source_comid` 与水站底图的 COMID 连接。只画其他可达站时选 `is_local=False` 且 `reachable=True`。`hops` 为水站有向边的最短跳数，本地为 0，当前模型三层传播范围外为 −1。不可达站的模型贡献按 0 保留。可达只表示模型结构允许信息到达。

```python
from pathlib import Path
import pandas as pd

folder = Path("OutPut/IG解释/测试集/分站点解释/浓度")
points = pd.read_csv(folder / "分点贡献地图数据" / "TN_source_map.csv")
sites = points.loc[points.target_comid == 43093011]
other = sites.loc[~sites.is_local & sites.reachable]
cols = ["source_comid", "source_lon", "source_lat", "internal_pct",
        "natural_pct", "human_pct", "external_pct", "total_pct"]
print(other[cols].sort_values("total_pct", ascending=False))

entries = pd.read_csv(folder / "城市入口贡献明细" / "TN_city_entries.csv")
print(entries.loc[(entries.target_comid == 43093011) & (entries.source_comid == 43090754)])
```

## 计算方法

- **目标与基线**　逐月解释一个水站的标准化对数预测值。标准化输入的零点对应训练期预处理后的均值。固定图结构、边偏置和模型权重。测试集使用 2003、2008、2013、2018 和 2022 年的 60 个月。完整时间序列使用 2000 年 1 月至 2023 年 12 月的全部 288 个月。两种时间范围都沿用训练期标准化参数和站点掩码。TN 分析 118 个目标站，TN_FLUX 按训练掩码分析 112 个目标站。两者均保留 118 个水站作为输入。
- **内源与外源**　内源为动态水质 AN、DO、CODMn、EC、pH、Tur。外源自然因素为 PET、RO 和全部 12 个水站静态属性。外源人为因素为城市社会经济变量 ALP、ISA、FERT、AGRI、GDP1、GDP2、GDP3。
- **本地与其他站**　水站特征按输入水站归属。城市特征按城市信息实际进入河网的水站归属。入口就是目标站时计入本地人为贡献，经其他水站传入时计入相应来源站。一个城市可通过多条边贡献给同一目标站。
- **城市拆分**　当前模型的城市编码逐行独立，交叉注意力按接收水站归一化。脚本按城市到水站的每条边复制城市输入，保留边次序和对应偏置，各副本沿相同积分路径同步变化。每个副本单独求梯度，按链式法则将同一城市各边的有符号 IG 相加可还原原始城市 IG。脚本逐月核对拆分前后模型输出。每条边的贡献来自 IG，无需按注意力权重或连接数分摊。
- **计算加速**　根据有向河网与模型层数查找每个目标的可达来源。拆分城市后，来源集合互不相交的目标共用一次反向传播，再按来源索引提取各自的 IG。进度条沿用全局函数，打印的误差对应同组预测之和。请用 `completeness.csv` 查看单站误差。
- **百分比**　对每个水站输入或城市入口边的每个特征，先逐月取 IG 绝对值，再对所选月份求均值。按来源或特征加总后，统一除以该目标站全部输入的贡献强度，再乘 100。每站 27 项特征占比之和、118 个来源站占比之和均为 100%。筛除本地后仍用原分母。`external_pct = natural_pct + human_pct`，`total_pct = internal_pct + external_pct`。外源小计不能再与自然、人为重复相加。
- **与全局图的关系**　全局图对全部有效站预测之和求 IG，按该特征所属节点和月份平均绝对值。局部图解释单站，沿来源累加贡献强度以保证与地图可加。不同来源的有符号贡献可能抵消，逐站百分比的平均值无法还原全局百分比。
- **方向与蜂群**　图中每个点对应一个所选月份的一个可达水站输入或一条可达城市入口边。横坐标为有符号 IG，正值推高相对基线的预测，负值拉低预测。默认反双曲正弦刻度按站自适应，刻度标注为原始 IG。颜色在每个特征内部从低值蓝到高值红，恒定值用中间色。跨站比较请读取刻度和表格。表内 `*_signed_ig` 保留有符号的月均净贡献，`*_abs_ig` 表示月均贡献强度。
- **数值检查**　`convergence_delta` 等于每站每月的有符号 IG 总和减去预测差 `F(x) - F(0)`。当前测试集的 64 步结果中，TN 和 TN_FLUX 的绝对误差中位数分别约 0.00275 和 0.00294，最大值约 0.05278 和 0.03581。对预测差接近零或误差偏大的月份，可增加步数复核。IG 反映训练模型相对基线的预测归因，不能直接解释为实际污染负荷、输移比例或因果效应。

逐站 NPZ 的 `water_ig` 和 `city_ig` 依次按月份、可达来源水站或城市入口边、特征排列。对应输入保存在 `water_value` 和 `city_value`。`source` 记录水站下标，`city_idx`、`entry` 和 `edge_row` 记录城市、入口水站及原始边下标。可用 `dates`、`water_nm`、`city_nm` 和两组特征名对照。

## 回归测试

运行 `python -m unittest src.explain.test_local_ig`。测试构造三个水站共享一个城市的微型河网，检查有向传播范围、拆分后还原的城市 IG 与原图单站 IG 的一致性，以及城市明细与地图的加总关系。测试无需真实权重。
