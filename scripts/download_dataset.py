# Download the Open-Jev dataset from Hugging Face and save it to disk.
# Usage: python scripts/download_dataset.py <repo_id> <local_dir>

import os
import sys

import datasets


def main():
    repo_id = sys.argv[1]
    local_dir = sys.argv[2]
    print(f'loading dataset {repo_id} from huggingface', flush=True)
    ds = datasets.load_dataset(repo_id)
    print(ds, flush=True)
    for split in ds:
        print(f'split={split} rows={len(ds[split])} columns={ds[split].column_names}', flush=True)
    os.makedirs(local_dir, exist_ok=True)
    ds.save_to_disk(local_dir)
    print(f'dataset saved to {local_dir}', flush=True)


if __name__ == '__main__':
    main()