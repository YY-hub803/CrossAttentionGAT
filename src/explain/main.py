"""IG 统一入口。直接运行本文件，或在项目根目录执行 python -m src.explain.main。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain.ig_results import DEFAULT_ROOT, RAW, export_global_results, redraw_dir, result_dir
from src.explain.local_results import export_results, select_archives


# ==================== 日常只需调整这里 ====================
RUN_GLOBAL = True                 # 全局解释
RUN_LOCAL = True                  # 分站点解释
TARGETS = ('TN', 'TN_FLUX')       # 浓度、通量。也可只写 'TN' 或 'TN_FLUX'
TIME_RANGE = 'test'               # test 仅测试集，full 完整时间序列（训练、验证和测试）
MODE = 'all'                      # all 计算并导出，compute 只算 IG，redraw 从 NPZ 重新导出
STEPS = 64                        # IG 积分步数，其他步数另存
DEVICE = 'auto'                   # auto / cpu / cuda
OUTPUT_ROOT = DEFAULT_ROOT        # 默认 项目根目录/OutPut/IG解释，可改为自己的目录

# 仅限分站点。两项都为 None 时计算全部有效站点，指定站点时只填其中一项。
COMIDS = None                     # 例如 ['43093011', '43090754']
SITES = None                      # 例如 [97]，下标从 0 开始

PLOT = True                       # False 仍导出排序、蜂群点和各类贡献表
LANG = 'zh'                       # zh 中文，en 英文
LINEAR = False                    # True 使用线性 IG 横轴
# =========================================================


def _jobs(local):
    targets = (TARGETS,) if isinstance(TARGETS, str) else tuple(TARGETS)
    if not targets or len(set(targets)) != len(targets):
        raise ValueError('请指定至少一个目标变量，不要重复')
    if MODE not in ('all', 'compute', 'redraw') or LANG not in ('zh', 'en'):
        raise ValueError('请检查 MODE 和 LANG 设置')
    return [(target, result_dir(target, local=local, steps=STEPS, root=OUTPUT_ROOT, time_range=TIME_RANGE))
            for target in targets]


def global_main():
    """全局 IG。始终按训练时的有效站点解释，不受分站点筛选影响。"""
    for target, folder in _jobs(local=False):
        raw = redraw_dir(folder) if MODE == 'redraw' else folder / RAW
        archive = raw / f'{target}_ig_attributions.npz'
        if MODE != 'redraw':
            from src.explain.global_feature_ig import run_global
            run_global(target, archive, STEPS, DEVICE, time_range=TIME_RANGE)
        if MODE != 'compute':
            export_global_results(archive, plot=PLOT, lang=LANG, linear=LINEAR,
                                  time_range=TIME_RANGE, steps=STEPS)


def local_main():
    """分站点 IG。每个目标站独立出图，按模型汇总地图和贡献表。"""
    for target, folder in _jobs(local=True):
        if MODE == 'redraw':
            paths = select_archives(redraw_dir(folder), target, STEPS, SITES, COMIDS)
        else:
            from src.explain.local_ig import run_local
            paths = run_local(target, folder / RAW, STEPS, DEVICE, SITES, COMIDS, time_range=TIME_RANGE)
        if MODE != 'compute':
            export_results(paths, plot=PLOT, lang=LANG, linear=LINEAR, time_range=TIME_RANGE)


def main():
    if not RUN_GLOBAL and not RUN_LOCAL:
        raise ValueError('请至少开启 RUN_GLOBAL 或 RUN_LOCAL')
    if RUN_LOCAL and SITES is not None and COMIDS is not None:
        raise ValueError('SITES 和 COMIDS 只能指定一项')
    if RUN_GLOBAL:
        global_main()
    if RUN_LOCAL:
        local_main()


if __name__ == '__main__':
    main()
