"""局部 IG 回归测试。在项目根目录运行 python -m unittest src.explain.test_local_ig。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from src.explain.global_feature_ig import compute_global_ig, month_indices
from src.explain.local_ig import compute_sites, independent_groups, source_hops
from src.explain.local_results import summarize
from src.models.c2w_gat import C2WGATModel, EDGE_CITY_WATER, EDGE_WATER
from src.utils.get_set_loader import HeteroDataset


class LocalIGTest(unittest.TestCase):
    def test_month_indices(self):
        dates = pd.date_range('2000-01-01', '2023-12-01', freq='MS')
        # 训练时验证年优先，即使被重复列为测试年也必须排除。
        stats = dict(test_years=[2003, 2005, 2008, 2013, 2018, 2022], val_years=[2005, 2011, 2016])
        test = month_indices(dates, stats, 'test')
        self.assertEqual(len(test), 60)
        self.assertEqual(dates[test].year.unique().tolist(), [2003, 2008, 2013, 2018, 2022])
        np.testing.assert_array_equal(month_indices(dates, stats, 'full'), np.arange(288))
        with self.assertRaisesRegex(ValueError, '月份'):
            month_indices(dates[:12], stats, 'test')

    def test_hops(self):
        edges = torch.tensor([[0, 1, 2], [1, 2, 3]])
        hops = source_hops(edges, 4, layers=2)
        np.testing.assert_array_equal(hops[3], [-1, 2, 1, 0])
        np.testing.assert_array_equal(hops[0], [0, -1, -1, -1])
        self.assertEqual(len(independent_groups(hops, [0, 3])), 1)
        self.assertEqual(len(independent_groups(hops, [1, 3])), 2)

    def test_shared_city(self):
        # 水站 0 流向 1，水站 2 独立。城市 A 同时连接三个水站，城市 B 连接站 1。
        edges = {EDGE_WATER: torch.tensor([[0], [1]]),
                 EDGE_CITY_WATER: torch.tensor([[0, 1, 0, 0], [0, 1, 1, 2]])}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            ds = HeteroDataset(torch.randn(3, 2, 2), torch.zeros(3, 2, 1),
                               torch.randn(2, 2, 1), {}, edges)
            model = C2WGATModel(water_dyn_feat=2, city_dyn_feat=1, hidden_size=8, output_size=1,
                                drop_rate=0, gat_layers=1, edge_index_dict=edges, device='cpu')
        model.eval().requires_grad_(False)
        model.c2w_attn.edge_bias.copy_(torch.tensor([0., -0.3, 0.4, 0.]))
        meta = dict(target='TN', channel=0, dates=['01', '02'], water_nm=['10', '11', '12'],
                    city_nm=['A', 'B'], water_features=['AN', 'RO'], city_features=['ALP'],
                    xy=np.zeros((3, 2)), static_dim=0, edge_ids=[8, 2, 3, 5])
        with TemporaryDirectory() as folder:
            paths = compute_sites(model, ds, meta, Path(folder), [1, 2], 8, 'cpu')
            for site, path in zip([1, 2], paths):
                with np.load(path, allow_pickle=False) as archive:
                    data = dict(archive)
                # 直接按单个目标在原图求 IG，核对分组、按边计算再按城市还原的结果。
                ref = compute_global_ig(model, ds, [site], 0, 8, 'cpu')
                water = np.zeros_like(ref['water_ig'])
                city = np.zeros_like(ref['city_ig'])
                water[:, data['source']] = data['water_ig']
                for k, idx in enumerate(data['city_idx']):
                    city[:, idx] += data['city_ig'][:, k]
                np.testing.assert_allclose(water, ref['water_ig'], atol=1e-6)
                np.testing.assert_allclose(city, ref['city_ig'], atol=1e-6)
                tables, _ = summarize(data)
                points = tables['source_map'].set_index('source_idx')
                entries = tables['city_entries'].groupby('source_idx').human_pct.sum()
                np.testing.assert_allclose(entries.reindex(points.index, fill_value=0), points.human_pct)
                np.testing.assert_allclose(points.internal_pct + points.external_pct, points.total_pct)
                self.assertTrue((points.loc[~points.reachable, 'total_pct'] == 0).all())
                self.assertEqual(len(tables['feature_ranking']), 3)
                self.assertAlmostEqual(points.loc[site, 'total_pct'],
                                       tables['local_vs_other'].iloc[0].total_pct)
