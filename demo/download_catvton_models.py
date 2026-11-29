"""下载 CatV2TON 二维试衣所需的权重，供组员在新机器上准备环境。

用法（Windows 侧，任选一个装了 huggingface_hub 的环境）：
    python demo/download_catvton_models.py

下载内容与目标位置：
  1. alibaba-pai/EasyAnimateV4-XL-2-InP 的 transformer、vae、scheduler
     -> <catvton_home>/Models/EasyAnimateV4-XL-2-InP
  2. zhengchong/CatV2TON 的 512-64K -> <hf_cache>（HuggingFace 缓存）
  3. zhengchong/CatVTON 的 DensePose、SCHP -> <hf_cache>

只拉取 V2TONPipeline 实际 from_pretrained 的三个子目录：`modules/pipeline.py`
分别加载 `transformer`、`vae`、`scheduler`，并不加载 text_encoder / image_encoder。
重复运行会先查本地，已齐全则直接跳过。
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env_config import CONFIG, local_path

os.environ.setdefault('HF_ENDPOINT', CONFIG['hf_endpoint'])
# xet 存储后端在国内经常超时，强制走普通 HTTP。
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')

from huggingface_hub import snapshot_download

CACHE = local_path('hf_cache')
# 与 serve_qwen.py / run_catvton.py 保持一致：缓存落在 <HF_HOME>/hub 下，
# 否则本脚本下到 <cache_dir>/models--…，运行时却去 <HF_HOME>/hub 找，等于白下。
os.environ['HF_HOME'] = CACHE
CATVTON_HOME = Path(local_path('catvton_home'))
BASE_MODEL = CATVTON_HOME / 'Models' / 'EasyAnimateV4-XL-2-InP'

BASE_PATTERNS = ['model_index.json', 'scheduler/*', 'transformer/*', 'vae/*']

# 名称、仓库、文件模式、本地目录（None 表示进 HF 缓存）、完整性检查条目
TASKS = [
    ('EasyAnimate 基础模型', 'alibaba-pai/EasyAnimateV4-XL-2-InP', BASE_PATTERNS,
     str(BASE_MODEL), ['model_index.json', 'transformer', 'vae']),
    ('CatV2TON 推理权重 512-64K', 'zhengchong/CatV2TON', ['512-64K/*'], None, ['512-64K']),
    ('CatVTON 预处理权重 DensePose/SCHP', 'zhengchong/CatVTON', ['DensePose/*', 'SCHP/*'], None, ['DensePose', 'SCHP']),
]


def complete(path, entries):
    return all((Path(path) / entry).exists() for entry in entries)


def directory_size(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                continue
    return total


def owner_size(path):
    """缓存快照内部是符号链接，体积要算到 models--<repo> 这一层才准确。"""
    p = Path(path)
    if p.parent.name == 'snapshots':
        p = p.parents[1]
    return directory_size(p)


def ensure(task):
    name, repo, patterns, local_dir, entries = task

    if local_dir and complete(local_dir, entries):
        return Path(local_dir), 'already local'

    if not local_dir:
        try:
            cached = snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
            if complete(cached, entries):
                return Path(cached), 'already cached'
        except Exception:
            pass

    kwargs = {'allow_patterns': patterns}
    if local_dir:
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        kwargs['local_dir'] = local_dir
    return Path(snapshot_download(repo, **kwargs)), 'downloaded'


def main():
    print('HF 镜像:', CONFIG['hf_endpoint'])
    print('缓存目录:', CACHE)
    print('CatV2TON:', CATVTON_HOME)
    print()

    failed = []
    for index, task in enumerate(TASKS, 1):
        name = task[0]
        print('[%d/%d] %s' % (index, len(TASKS), name), flush=True)
        try:
            path, state = ensure(task)
        except Exception as exc:
            print('  失败: %s: %s' % (type(exc).__name__, exc), flush=True)
            failed.append(name)
            continue

        if not complete(path, task[4]):
            print('  缺少条目: %s' % path, flush=True)
            failed.append(name)
            continue
        print('  %s: %s (%.2f GB)' % (state, path, owner_size(path) / 1024 ** 3), flush=True)

    print()
    if failed:
        print('未完成:', ', '.join(failed))
        print('可重复运行本脚本续传。')
        return 1
    print('全部就绪。运行试衣前确认 local_env.json 的 catvton_home 与 python.catvton 正确。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
