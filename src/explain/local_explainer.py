"""按月计算 C2WGATModel 的分站点和全局积分梯度。"""
from pathlib import Path

import numpy as np
import torch
from captum.attr import IntegratedGradients
from torch_geometric.data import HeteroData
from tqdm import tqdm


class GlobalExplanation:
    """解释每个月所有有效站点的标准化预测值之和。"""

    def __init__(self, model, dataset, edge_index_dict, target_var_idx=0,
                 device='cpu', valid_indices=None):
        self.model = model.to(device).eval()
        self.model.device = device  # C2WGATModel.forward 还会显式读取 device
        self.data = dataset
        self.num_samples = len(dataset)
        self.device = device
        self.edge_index_dict = {k: v.to(device) for k, v in edge_index_dict.items()}
        self.target_var_idx = target_var_idx
        self.target_water_idx = None
        self.valid_indices = slice(None) if valid_indices is None else list(valid_indices)
        self.ig = IntegratedGradients(self.global_system_forward)

    def _predict(self, w_x, c_dyn):
        # Captum 的首维是插值点。每个点构成一张完整的图，节点编号和边顺序不变。
        # 主模型逐月独立计算，可以把这些图作为序列一次传入。
        frames = []
        for water, city in zip(w_x, c_dyn):
            data = HeteroData()
            data['water'].x = water
            data['city'].x_dyn = city
            data['water'].num_nodes = water.size(0)
            data['city'].num_nodes = city.size(0)
            for edge_type, edge_index in self.edge_index_dict.items():
                data[edge_type].edge_index = edge_index
            frames.append(data)
        return self.model(frames)[:, :, self.target_var_idx]  # [水站数, 插值点数]

    def global_system_forward(self, w_x, c_dyn):
        out = self._predict(w_x, c_dyn)
        return out[self.valid_indices].sum(dim=0)

    def _summarize(self, water, city, water_score, city_score):
        value = np.concatenate([water.mean(axis=0), city.mean(axis=0)])
        importance = np.concatenate([water_score.sum(axis=0), city_score.sum(axis=0)])
        return value, importance

    def explain(self, n_steps=64):
        """返回跨月平均 |IG|、逐月特征值与有符号 IG、逐月 |IG|。"""
        if self.num_samples == 0 or n_steps < 1:
            raise ValueError("样本数和 IG 积分步数必须大于 0")

        all_value, all_importance = [], []
        water_scores, city_scores, deltas = [], [], []
        desc = "全局分析" if self.target_water_idx is None else f"站点 {self.target_water_idx} 分析"
        for t in tqdm(range(self.num_samples), desc=desc):
            sample = self.data[t]
            w_x = sample['water'].x.unsqueeze(0).to(self.device)      # [1, Nw, Fw]
            c_dyn = sample['city'].x_dyn.unsqueeze(0).to(self.device)  # [1, Nc, Fc]

            # 标准化空间的全零基线对应训练时的特征均值（部分特征已取对数）。
            (attr_w, attr_c), delta = self.ig.attribute(
                inputs=(w_x, c_dyn),
                baselines=(torch.zeros_like(w_x), torch.zeros_like(c_dyn)),
                n_steps=n_steps,
                method='gausslegendre',
                internal_batch_size=16,
                return_convergence_delta=True)

            water_score = attr_w[0].detach().cpu().numpy()
            city_score = attr_c[0].detach().cpu().numpy()
            value, importance = self._summarize(
                w_x[0].detach().cpu().numpy(), c_dyn[0].detach().cpu().numpy(),
                water_score, city_score)
            all_value.append(value)
            all_importance.append(importance)
            water_scores.append(water_score)
            city_scores.append(city_score)
            deltas.append(delta.item())

        # 月份始终按数据集顺序排列。先保留符号，再计算强度，避免正负贡献相互抵消。
        sample_importance = {
            'value': np.stack(all_value),
            'importance': np.stack(all_importance),
            'water_score': np.stack(water_scores),
            'city_score': np.stack(city_scores),
            'convergence_delta': np.asarray(deltas),
        }
        result_t = {
            'water': np.abs(sample_importance['water_score']),
            'city_dyn': np.abs(sample_importance['city_score']),
        }
        results = {key: scores.mean(axis=0) for key, scores in result_t.items()}
        return results, sample_importance, result_t

    def plot_features_importance(self, results, target_node_idx, feature_names_dict,
                                 saveFolder, top_k=10, title=None):
        """按节点累加各特征的月均绝对贡献，展示排名靠前的变量。"""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch

        names = feature_names_dict['water'] + feature_names_dict['city_dyn']
        values = np.concatenate([results['water'].sum(axis=0), results['city_dyn'].sum(axis=0)])
        colors = (['#4A5A6A'] * len(feature_names_dict['water'])
                  + ['#B00000'] * len(feature_names_dict['city_dyn']))
        idx = np.argsort(values)[-top_k:]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(np.asarray(names)[idx], values[idx], color=np.asarray(colors)[idx])
        ax.set_xlabel('Sum over nodes of monthly mean |IG|')
        ax.set_title(f'Feature importance ({title or target_node_idx})')
        ax.legend(handles=[Patch(color='#4A5A6A', label='Water'),
                           Patch(color='#B00000', label='City')], loc='lower right')
        fig.tight_layout()
        fig.savefig(Path(saveFolder) / f'features_{target_node_idx}.png', dpi=200)
        plt.close(fig)


class LocalExplanation(GlobalExplanation):
    """解释一个目标站点。所有水站和城市仍参与消息传递。"""

    def __init__(self, model, dataset, edge_index_dict, target_water_idx,
                 target_var_idx=0, device='cpu'):
        super().__init__(model, dataset, edge_index_dict, target_var_idx, device)
        self.target_water_idx = target_water_idx
        self.ig = IntegratedGradients(self.warped)

    def warped(self, w_x, c_dyn):
        return self._predict(w_x, c_dyn)[self.target_water_idx]

    def _summarize(self, water, city, water_score, city_score):
        # 本站、其他水站、城市。每组按特征累加有符号 IG，保留全部微小贡献。
        i = self.target_water_idx
        other = np.arange(len(water)) != i
        importance = np.concatenate([
            water_score[i], water_score[other].sum(axis=0), city_score.sum(axis=0)])

        # 输入值对本月有贡献的节点取均值。没有贡献节点时仍保留完整列数。
        def active_mean(values, scores):
            active = np.any(scores != 0, axis=1)
            if not active.any():
                return np.zeros(values.shape[1], dtype=values.dtype)
            return values[active].mean(axis=0)

        value = np.concatenate([
            water[i], active_mean(water[other], water_score[other]), active_mean(city, city_score)])
        return value, importance

    def plot_node_pie(self, results, target_idx, saveFolder, title=None):
        """本站、其他水站和城市对目标预测的绝对贡献占比。"""
        import matplotlib.pyplot as plt

        water = results['water'].sum(axis=1)
        values = [water[target_idx], np.delete(water, target_idx).sum(), results['city_dyn'].sum()]
        fig, ax = plt.subplots(figsize=(6.5, 3.5))
        total = sum(values)
        if total > 0:
            labels = [f'{name}  {v / total:.1%}'
                      for name, v in zip(['Self', 'Other water', 'City'], values)]
            wedges, _ = ax.pie(values, startangle=90, colors=['#4A5A6A', '#A8A8A8', '#B00000'],
                               wedgeprops={'edgecolor': 'white'})
            ax.legend(wedges, labels, loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)
        else:
            ax.text(0.5, 0.5, 'All contributions are zero', ha='center')
        fig.suptitle(f'Contribution by source ({title or target_idx})')
        fig.tight_layout()
        fig.savefig(Path(saveFolder) / f'node_{target_idx}.png', dpi=200)
        plt.close(fig)

    def plot_node_seq(self, result_t, target_node_idx, saveFolder, dates, title=None):
        """按测试月份展示本站输入的绝对贡献，月份之间没有历史滞后关系。"""
        import matplotlib.pyplot as plt

        values = result_t['water'][:, target_node_idx, :].sum(axis=1)
        x = np.arange(len(dates))
        # 分开非连续的测试年份，避免把相隔多年的月份画成连续时间。
        starts = [i for i in x if i == 0 or dates[i][:4] != dates[i - 1][:4]]
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.bar(x, values, color='#425066')
        for i in starts[1:]:
            ax.axvline(i - 0.5, color='white', linewidth=2)
        centers = [(i + j - 1) / 2 for i, j in zip(starts, starts[1:] + [len(x)])]
        ax.set_xticks(centers, [dates[i][:4] for i in starts])
        ax.set_xlabel('Test year (January to December)')
        ax.set_ylabel('Sum of |IG|')
        ax.set_title(f'Own-site contribution by test month ({title or target_node_idx})')
        fig.tight_layout()
        fig.savefig(Path(saveFolder) / f'monthly_{target_node_idx}.png', dpi=200)
        plt.close(fig)
