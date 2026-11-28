"""本机环境配置读取。

路径与解释器按机器不同而不同，统一放在同目录的 local_env.json 里，
该文件已加入 .gitignore，不随仓库同步。缺失时回落到下面的默认值，
保证换机器后仍能启动（只是路径可能不对，需要自行补配置）。
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
FILE = BASE / 'local_env.json'

DEFAULTS = {
    'wsl_distro': 'Ubuntu',
    'python': {
        'lhm': '/opt/lhm-venv/bin/python',
        'fashn': '/opt/fashn-venv/bin/python',
        'catvton': '/root/miniconda/envs/catv2ton/bin/python',
    },
    'weights': {
        'windows': 'D:/AvatarPipeline/weights',
        'wsl': '/mnt/d/AvatarPipeline/weights',
    },
    'catvton_home': {
        'windows': 'C:/Users/Public/CatV2TON',
        'wsl': '/mnt/c/Users/Public/CatV2TON',
    },
    'hf_cache': {
        'windows': 'C:/Users/Public/.cache/huggingface',
        'wsl': '/mnt/c/Users/Public/.cache/huggingface',
    },
    'hf_home': {
        'windows': 'D:/AvatarPipeline/hf-cache',
        'wsl': '/mnt/d/AvatarPipeline/hf-cache',
    },
    'hf_endpoint': 'https://hf-mirror.com',
}


def _merge(base, override):
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load():
    if FILE.exists():
        return _merge(DEFAULTS, json.loads(FILE.read_text(encoding='utf-8-sig')))
    return DEFAULTS


CONFIG = load()


def python_path(role):
    return CONFIG['python'][role]


def local_path(group, flavour='windows'):
    return CONFIG[group][flavour]
