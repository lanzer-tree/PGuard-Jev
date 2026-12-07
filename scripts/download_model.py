# Download the backbone weights from Hugging Face (ModelScope fallback).
# Usage: python scripts/download_model.py <repo_id> <local_dir>

import os
import sys


def main():
    repo_id = sys.argv[1]
    local_dir = sys.argv[2]
    os.makedirs(local_dir, exist_ok=True)
    print(f'downloading model {repo_id} -> {local_dir}', flush=True)
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id,
            local_dir=local_dir,
            max_workers=16,
            ignore_patterns=["global_step*"],
        )
    except Exception as e:
        print(f'huggingface download failed: {e}; trying modelscope', flush=True)
        from modelscope import snapshot_download as ms_snapshot_download
        ms_snapshot_download(
            repo_id,
            local_dir=local_dir,
            max_workers=16,
        )
    if not os.path.exists(os.path.join(local_dir, 'config.json')):
        raise RuntimeError(f'download failed: {local_dir} has no config.json')
    print('model download done', flush=True)
    for name in sorted(os.listdir(local_dir)):
        path = os.path.join(local_dir, name)
        if os.path.isfile(path):
            print(f'  {name}  {os.path.getsize(path) / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    main()