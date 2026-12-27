# C2WGATModel 积分梯度分析

在已有的模型环境里安装 Captum 和 tqdm，从项目根目录运行。也可以直接修改 `explain.py` 顶部的目标、站点下标和积分步数。

```bash
python -m pip install captum tqdm

# 先解释第一个水站的 TN 浓度，并绘制特征排名、贡献占比和逐月贡献
python -m src.explain.explain --target TN --sites 0 --plot

# 解释指定站点的通量，同时计算全部有效站点的全局归因
python -m src.explain.explain --target TN_FLUX --sites 0 2 9 --mode both --plot

# 仅做全局分析
python -m src.explain.explain --target TN --mode global

# 使用 CPU 逐站解释全部有效站点
python -m src.explain.explain --target TN_FLUX --device cpu --steps 64
```

默认使用 TN、分站点模式和 64 步 Gauss–Legendre 积分，有 CUDA 时自动使用 GPU。`--sites` 接收从 0 开始的水站行号，顺序与 `waterPoints.csv` 一致。省略它会逐个解释全部有效站点。全局模式始终使用全部有效输出站点。

## 解释对象

- 脚本读取当前配置对应的 `best_state.pt` 和 `train_stats.json`。若配置中的原始项目路径不存在，脚本会使用当前仓库根目录。无需运行训练程序。
- 当前测试期为 2003、2008、2013、2018、2022 年，共 60 个月。模型逐月独立预测。TN 覆盖 118 站，TN_FLUX 按低流量掩码选择 112 站。两者都保留全部 118 个水站、71 个城市和原始图拓扑作为输入。
- 对水站的 12 个静态属性、8 个动态特征和城市的 7 个社会经济特征同时积分。零基线对应训练期预处理后的特征均值。归因单位与模型的标准化对数输出相同，不能直接解读为 mg/L 或 g/s。
- 全局目标是当月有效站点预测值之和。先计算该目标的有符号 IG，再取绝对值统计强度。不同站点的反向贡献会抵消，因而与各站绝对贡献之和可能不同。

## 如何读取结果

结果保存在 `OutPut/<模型目录>/IG_explain_<目标>/`。文件名中的 `i` 是水站下标或 `global`。同一目标和下标再次运行会更新对应文件。`--plot` 会将图片写入该目录的 `vis/`。

| 文件 | 内容 |
| --- | --- |
| `results_i.pkl` | 各输入节点、各特征的跨月平均绝对 IG。水站 `water` 为 [118, 20]，城市 `city_dyn` 为 [71, 7]。 |
| `results_t_i.pkl` | 逐月绝对 IG，两个数组在首维保留 60 个月。 |
| `importance_i.pkl` | 逐月有符号归因 `water_score` 和 `city_score`，以及汇总的 `value`、`importance`、列名 `columns`、月份 `dates`、节点名和完整性误差等。 |

分站点汇总的 47 列依次为本站 20 列、其他水站 20 列、城市 7 列。每组的 `importance` 按特征累加有符号 IG。`value` 保留本站输入，对其他组取当月有非零贡献节点的标准化输入均值，空组填零。全局汇总共 27 列，按水站和城市分别对所有输入节点取特征均值、对 IG 求和。

`convergence_delta` 是逐月有符号 IG 总和减去预测差 `F(x) - F(0)` 的结果。可结合预测差检查误差大小，增大 `--steps` 后比较结果是否稳定。IG 描述模型相对基线的预测贡献，不能单凭它推断因果关系。
