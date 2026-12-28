"""用微型 NPZ 测试统一入口，无需模型权重。"""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.explain import main as app
from src.explain.ig_results import RAW, archive_dir, export_global_results, redraw_dir, result_dir
from src.explain.local_results import select_sites


class IGResultsTest(unittest.TestCase):
    def test_redraw(self):
        # 两个月、两个水站、一个城市。局部示例中该城市通过两个入口到达目标。
        with TemporaryDirectory() as tmp:
            for target, name in [('TN', '浓度'), ('TN_FLUX', '通量')]:
                water = np.array([[[1., 2.], [-3., 4.]], [[5., -6.], [7., 8.]]])
                meta = dict(target=target, dates=['2003-01', '2003-02'], n_steps=64, static_dim=0,
                            water_nm=['10', '11'], city_nm=['A'], water_features=['AN', 'RO'],
                            city_features=['ALP'], water_ig=water, water_value=water * 2)
                global_dir = Path(tmp) / '全局解释' / name / RAW
                global_dir.mkdir(parents=True)
                city = np.array([[[1.]], [[-2.]]])
                np.savez(global_dir / f'{target}_ig_attributions.npz', **meta,
                         city_ig=city, city_value=city * 2, convergence_delta=[0., 0.])
                local = Path(tmp) / '分站点解释' / name / RAW
                local.mkdir(parents=True)
                c = np.array([[[2.], [-1.]], [[1.], [-3.]]])
                np.savez(local / f'{target}_11_ig.npz', **meta, site=1, keep=[True, True],
                         source=[0, 1], hops=[1, 0], xy=np.zeros((2, 2)), city_idx=[0, 0],
                         entry=[0, 1], edge_row=[0, 1], edge_ids=[9, 3], city_ig=c,
                         city_value=np.repeat(city * 2, 2, axis=1), convergence_delta=[0., 0.],
                         prediction_diff=water.sum((1, 2)) + c.sum((1, 2)))
                # 同时存放另一组月份，确认切换重绘时读取各自的数据。
                for src in (global_dir, local):
                    file = next(src.glob('*.npz'))
                    full = Path(tmp) / '完整时间序列' / file.relative_to(tmp)
                    full.parent.mkdir(parents=True)
                    with np.load(file) as archive:
                        data = dict(archive)
                    data.update(time_range='full', dates=['2000-01', '2000-02'])
                    np.savez(full, **data)
            # 旧版没有时间范围目录和字段。重绘时只能作为测试集，且不改写旧目录。
            with patch.multiple(app, MODE='redraw', OUTPUT_ROOT=tmp, PLOT=False, TIME_RANGE='test',
                                TARGETS=('TN', 'TN_FLUX'), COMIDS=[11], SITES=None,
                                RUN_GLOBAL=True, RUN_LOCAL=True, STEPS=64):
                app.main()
                app.TIME_RANGE = 'full'
                app.main()
            for target, name in [('TN', '浓度'), ('TN_FLUX', '通量')]:
                for scope in ['全局解释', '分站点解释']:
                    self.assertEqual([p.name for p in (Path(tmp) / scope / name).iterdir()], [RAW])
                    root = Path(tmp) / '测试集' / scope / name
                    stem = target if scope == '全局解释' else f'{target}_11'
                    ranking = pd.read_csv(root / '特征重要性排序结果' / f'{stem}_ig_feature_ranking.csv')
                    points = pd.read_csv(root / '蜂群图结果' / f'{stem}_ig_beeswarm.csv')
                    self.assertAlmostEqual(ranking.share_pct.sum(), 100)
                    self.assertEqual(len(points), ranking.n_points.sum())
                    self.assertEqual(points.feature.unique().tolist(), ranking.feature.tolist())
                    self.assertEqual(points.target.unique().tolist(), [target])
                    self.assertFalse((root / '特征贡献叠加图').exists())
                    an = points[points.feature == 'AN']
                    self.assertEqual(an.signed_ig.tolist(), [1., -3., 5., 7.])
                    self.assertEqual(an.feature_value.tolist(), [2., -6., 10., 14.])
                    self.assertEqual(an.month.tolist(), ['2003-01'] * 2 + ['2003-02'] * 2)
                    full = Path(tmp) / '完整时间序列' / scope / name
                    file = full / '蜂群图结果' / f'{stem}_ig_beeswarm.csv'
                    self.assertEqual(pd.read_csv(file).month.unique().tolist(), ['2000-01', '2000-02'])
                city = points[points.feature == 'ALP']
                self.assertEqual(city.edge_id.tolist(), [9, 3, 9, 3])
                self.assertEqual(city.source_comid.tolist(), [10, 11, 10, 11])
                self.assertEqual(city.signed_ig.tolist(), [2., -1., 1., -3.])
                self.assertTrue((root / '分点贡献地图数据' / f'{target}_selected_source_map.csv').is_file())
                self.assertFalse((root / '分点贡献地图数据' / f'{target}_source_map.csv').exists())

    def test_time_range_isolation(self):
        with TemporaryDirectory() as tmp:
            for local in [False, True]:
                for target in ['TN', 'TN_FLUX']:
                    test = result_dir(target, local=local, root=tmp)
                    full = result_dir(target, local=local, root=tmp, time_range='full')
                    self.assertEqual(test.relative_to(tmp).parts[0], '测试集')
                    self.assertEqual(full.relative_to(tmp).parts[0], '完整时间序列')
                    self.assertEqual(test.relative_to(tmp).parts[1:], full.relative_to(tmp).parts[1:])
                    old = Path(tmp) / test.parent.name / test.name / RAW
                    old.mkdir(parents=True)
                    self.assertEqual(redraw_dir(test), old)
                    self.assertEqual(redraw_dir(full), full / RAW)
                    (test / RAW).mkdir(parents=True)
                    self.assertEqual(redraw_dir(test), test / RAW)
                    meta = dict(target=target, n_steps=64, time_range='full')
                    self.assertEqual(archive_dir(full / RAW / 'a.npz', meta, local), full)
                    with self.assertRaisesRegex(ValueError, '时间范围'):
                        archive_dir(test / RAW / 'a.npz', meta, local)
            path = Path(tmp) / 'old.npz'
            np.savez(path, target='TN', n_steps=64)
            with self.assertRaisesRegex(ValueError, '时间范围'):
                export_global_results(path, time_range='full')
            with self.assertRaisesRegex(ValueError, '时间范围'):
                result_dir('TN', local=False, time_range='invalid')

    def test_selection_and_steps(self):
        meta = dict(target='TN_FLUX', keep=[True, False], water_nm=['10', '11'])
        self.assertEqual(select_sites(meta), [0])
        self.assertEqual(select_sites(meta, comids='10'), [0])
        with self.assertRaises(ValueError):
            select_sites(meta, comids=['11'])
        with self.assertRaises(ValueError):
            select_sites(meta, sites=[0], comids=['10'])
        self.assertNotEqual(result_dir('TN', local=True), result_dir('TN', local=True, steps=8))
