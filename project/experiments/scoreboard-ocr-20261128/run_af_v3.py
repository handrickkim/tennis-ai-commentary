"""고정된 점수판 판독기 v3(scoreboard-winner-za-20261126, freeze_za_final_v3.json)를 수정 없이 호출하고 출력만 이 폴더로 보낸다.
GPU 미사용(OpenCV CPU). 정답 CSV 는 score 단계에서 결과 확인에만 사용. 사용: python run_af_v3.py check|predict|score"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scoreboard-winner-za-20261126'))
import af_eval_v3 as A  # noqa: E402
A.OUT = HERE / 'results_af'   # 기존 폴더(results_af) 대신 새 폴더에 저장
if __name__ == '__main__':
    {'check': A.check, 'predict': A.predict, 'score': A.score}[sys.argv[1]]()
