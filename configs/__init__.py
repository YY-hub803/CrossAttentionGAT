"""配置加载器：支持按变量自动选择 config_FLUX.yaml / config_CONC.yaml。

选择优先级（高 -> 低）：
  1. 显式传入的 config_path 参数
  2. 环境变量 MODELING_VARIABLE（也兼容 MODELING_VAR / MODELING_TARGET）
       值：TN / TN_FLUX，或别名 CONC / FLUX / CONCENTRATION / 浓度 / 通量
  3. 环境变量 MODELING_CONFIG
       - 若为存在的文件路径：直接使用（兼容旧用法）
       - 若为变量名/别名：映射到对应配置文件
  4. 默认 config_FLUX.yaml

示例：
  set MODELING_VARIABLE=TN        -> config_CONC.yaml（浓度单目标）
  set MODELING_VARIABLE=TN_FLUX   -> config_FLUX.yaml（通量单目标）
"""
import os
import re

import yaml
from typing import Dict, Any

_HERE = os.path.dirname(os.path.abspath(__file__))

# 变量名 / 别名 -> 配置文件
CONFIG_BY_VARIABLE = {
    "TN": "config_CONC.yaml",
    "CONC": "config_CONC.yaml",
    "CONCENTRATION": "config_CONC.yaml",
    "浓度": "config_CONC.yaml",
    "TN_FLUX": "config_FLUX.yaml",
    "FLUX": "config_FLUX.yaml",
    "通量": "config_FLUX.yaml",
}


def _norm_variable(value) -> str:
    return str(value).strip().replace("-", "_").replace(" ", "_").upper()


def config_path_for_variable(variable) -> str:
    key = _norm_variable(variable)
    if key not in CONFIG_BY_VARIABLE:
        raise ValueError(
            f"未知变量 {variable!r}：可用变量为 TN（CONC/浓度）或 TN_FLUX（FLUX/通量）")
    return os.path.join(_HERE, CONFIG_BY_VARIABLE[key])


def resolve_config_path(config_path: str = None, variable: str = None) -> str:
    """按优先级解析最终使用的配置文件路径。"""
    if config_path:
        return config_path

    # 环境变量中显式指定的变量名优先
    env_var = variable
    if not env_var:
        for name in ("MODELING_VARIABLE", "MODELING_VAR", "MODELING_TARGET"):
            if os.environ.get(name):
                env_var = os.environ[name]
                break
    if env_var:
        return config_path_for_variable(env_var)

    # 兼容旧的 MODELING_CONFIG：既可是文件路径，也可是变量名
    env_cfg = os.environ.get("MODELING_CONFIG")
    if env_cfg:
        if os.path.exists(env_cfg):
            return env_cfg
        key = _norm_variable(env_cfg)
        if key in CONFIG_BY_VARIABLE:
            return os.path.join(_HERE, CONFIG_BY_VARIABLE[key])
        raise FileNotFoundError(
            f"MODELING_CONFIG={env_cfg!r} 既不是已存在的配置文件，也不是可用变量"
            f"（TN / TN_FLUX / CONC / FLUX）")

    return os.path.join(_HERE, "config_FLUX.yaml")


class ConfigLoader:
    """配置加载器 - 从 YAML 文件加载配置"""

    def __init__(self, config_path: str = None, variable: str = None):
        self.variable = variable
        self.config_path = resolve_config_path(config_path=config_path, variable=variable)
        self.config = self._load_config()

    def _load_config(self) -> Dict[str, Any]:
        """加载 YAML 配置文件，支持变量替换"""
        with open(self.config_path, 'r', encoding='utf-8') as f:
            content = f.read()

        while True:
            # 匹配 ${variable} 模式
            matches = re.findall(r'\$\{([^}]+)\}', content)
            if not matches:
                break
            raw_config = yaml.safe_load(content)
            replaced = False
            for match in matches:
                # 获取变量路径（支持点分隔，如 data_dirs.info）
                value = self._get_nested_value(raw_config, match)
                if value:
                    content = content.replace(f'${{{match}}}', str(value))
                    replaced = True

            if not replaced:
                break
        return yaml.safe_load(content)

    def _get_nested_value(self, config: Dict, path: str):
        """获取嵌套字典中的值，支持点分隔路径"""
        keys = path.split('.')
        value = config
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            # 如果找不到变量，检查环境变量
            return os.environ.get(path)

    def get(self, key: str, default=None):
        """获取配置值，支持点分隔路径"""
        keys = key.split('.')
        current = self.config
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        return current


# 全局配置实例
config = ConfigLoader()
