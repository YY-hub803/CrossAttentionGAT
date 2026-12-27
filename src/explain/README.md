# C2WGATModel 全局特征贡献分析

`global_feature_ig.py` 加载已训练的 TN 或 TN_FLUX 模型，计算积分梯度（IG）。`feature_plots.py` 用同一组 IG 生成全局贡献排序图和蜂群图。两幅图均展示全部 27 个特征，行顺序相同。

## 运行

在项目根目录、已有主模型依赖的环境中执行。两种目标可以单独运行。

```bash
python -m pip install captum tqdm "matplotlib>=3.6"
python -m src.explain.global_feature_ig --target TN
python -m src.explain.global_feature_ig --target TN_FLUX
```

默认采用 64 步 Gauss–Legendre 积分，有 CUDA 时自动使用 GPU。可用 `--steps 128` 增加积分步数，用 `--device cpu` 指定 CPU。脚本读取模型目录的 `best_state.pt` 和训练统计量，无需重新训练。若 YAML 中的原项目路径不存在，会自动切换到当前仓库根目录。

## 特征分组

| 来源 | 分组 | 特征 | 数量 |
| --- | --- | --- | ---: |
| 内源 | 动态水质 | AN、DO、CODMn、EC、pH、Tur | 6 |
| 外源 | 自然因素 | 水站气象水文变量 PET、RO 和全部静态属性（9 个 ATTR、3 个 SOIL） | 14 |
| 外源 | 人为因素 | 城市社会经济变量 ALP、ISA、FERT、AGRI、GDP1、GDP2、GDP3 | 7 |

静态属性按训练时的 CSV 表头顺序读取。图中保留原始特征名，便于对照数据文件。颜色图例对应上述研究分组。分组本身不能证明污染来源或因果关系。

## 排序和蜂群图的含义

1. **解释目标**　每个月对全部有效输出站点的标准化预测值求和，再对该和计算 IG。TN 取 118 个站点，TN_FLUX 按训练掩码取 112 个站点。输入仍保留完整河网和全部城市。零基线对应训练期预处理后的均值。IG 与模型的标准化对数输出同尺度，不能直接作为浓度或通量。
2. **全局排名**　每个特征在所属输入节点和测试月份上计算平均绝对 IG，再除以 27 个特征的平均绝对 IG 之和，换算为百分比。这样不会因为水站比城市多就直接提高水站特征的权重。全局目标中不同输出站点的反向贡献可能抵消。
3. **蜂群图**　每个点对应一个输入节点在一个月的有符号 IG。当前 60 个测试月中，每项水站特征有 118 × 60 = 7,080 个点，每项城市特征有 71 × 60 = 4,260 个点。静态属性随月份重复，同一属性在不同站点的差异得以保留。正值表示相对基线推高预测，负值表示拉低预测。
4. **颜色和横轴**　特征名旁的色块标明分组。点从蓝到红表示本特征取值从低到高，按该列第 5 至第 95 百分位映射，超出范围使用两端颜色。默认横轴使用反双曲正弦刻度，刻度标签表示实际 IG 值，所有点都保留。可加 `--linear` 切换线性刻度。蜂群图采用 SHAP 风格的排布，贡献值由 IG 算法计算。

## 输出与重绘

输出保存在 `OutPut/<模型目录>/global_feature_ig/`。以下以 TN 为例。

| 文件 | 内容 |
| --- | --- |
| `TN_ig_feature_ranking.png` | 全局特征贡献排序图，300 dpi |
| `TN_ig_beeswarm.png` | IG 蜂群图，300 dpi |
| `TN_ig_feature_ranking.csv` | 排名、特征名、来源、分组、点数、平均绝对 IG 和贡献占比 |
| `TN_ig_attributions.npz` | 逐月特征值和有符号 IG，维度依次为月份、输入节点、特征。另含特征名、节点名、测试月份、有效站点下标、积分步数与完整性误差 |

如需调整配色、字号或坐标轴，可直接重绘，无需加载模型。以下命令会更新同目录下的图片和 CSV。无中文字体时图片自动使用英文标签。

```bash
python -m src.explain.feature_plots OutPut/C2WGATModel_H128_CONC/global_feature_ig/TN_ig_attributions.npz --linear
```

`convergence_delta` 等于当月有符号 IG 总和减去预测差 `F(x) - F(0)`。可结合预测差检查误差大小，并增加积分步数复核排名是否稳定。
