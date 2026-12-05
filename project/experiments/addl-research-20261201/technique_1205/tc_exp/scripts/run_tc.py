"""TC/TS 학습 래퍼. r1 train.py(B_s42 학습 코드)를 **수정 없이** 불러오고, ROOT·지시문·정답 문자열만 바꾼다.
하이퍼파라미터(B와 동일): LoRA r16/α32/dropout 0.05(언어 모델 q,k,v,o,gate,up,down), lr 1e-4, 누적 4, grad clip 1.0, 2 epoch, natural, seed 42, NF4, 비전 인코더 고정, 11 GiB 감시.
TC와 TS는 ROOT(=train.jsonl 라벨)만 다르다.
usage: run_tc.py probe --root TC | run_tc.py train --root TC --tag TC --epochs 2 [--limit 40]"""
import argparse, json, sys
from pathlib import Path
E = Path(__file__).resolve().parents[1]; EXP = E.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(EXP / 'tennisvl-qlora-20261128/scripts'))
sys.path.insert(0, str(E / 'scripts'))
from prompt_tc import PROMPT_TECH  # noqa: E402
import train as T  # noqa: E402
a = argparse.ArgumentParser(); a.add_argument('mode'); a.add_argument('--root', required=True, choices=['TC', 'TS']); a.add_argument('--tag')
a.add_argument('--epochs', type=int, default=2); a.add_argument('--limit', type=int, default=0); x = a.parse_args()
T.ROOT = E / x.root
T.PROMPT5 = PROMPT_TECH   # train()/probe() 가 c3.PROMPT = PROMPT5 로 설정 → 기술 지시문
T.target_text = lambda t: json.dumps({'technique': t['technique']}, ensure_ascii=False, separators=(',', ':'))
if x.mode == 'probe': T.probe()
else: T.train(x.tag, x.epochs, x.limit, 'natural', 42)
