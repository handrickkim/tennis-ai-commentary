"""Command-line export of the current review state as a NEW dataset version (same as the UI button).
Usage: $TENNIS_WORKSPACE/tennis-vlm-env/bin/python -B export_review.py [--state-dir DIR] [--export-root DIR]
Never overwrites the source dataset or an existing export folder."""
from __future__ import annotations
from pathlib import Path
import argparse, json, sys
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
from domain import Repository
from review_store import ReviewStore
from server import DEFAULT_DATASET, DEFAULT_ORACLE, DEFAULT_STATE, DEFAULT_EXPORT_ROOT, PROJECT

def main():
    p = argparse.ArgumentParser(description='검수 결과를 새 버전 데이터셋으로 내보내기')
    p.add_argument('--state-dir', type=Path, default=DEFAULT_STATE)
    p.add_argument('--export-root', type=Path, default=DEFAULT_EXPORT_ROOT)
    args = p.parse_args()
    store = ReviewStore(Repository(DEFAULT_DATASET, DEFAULT_ORACLE, PROJECT), args.state_dir, args.export_root)
    result = store.export_dataset()
    print(json.dumps({k: v for k, v in result.items() if k != 'files'}, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
