"""기존 v3 전수·변이 시험(../tennisvl-commentary-bridge-v3-20261128/test_bridge_v3.py)을 **파일 수정 없이** 그대로 실행한다.
대상: 원본 v3 / v3.1 (sys.modules['bridge_v3'] 를 대상 모듈로 바꿔 끼움). 결과는 이 폴더 results/rerun_<대상>/results/test_bridge_v3.json 에 저장(원본 v3 결과 파일은 건드리지 않음).
사용: python -I -B scripts/rerun_v3_tests.py v3|v3_1"""
import hashlib, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; EXP = ROOT.parent; V3DIR = EXP / 'tennisvl-commentary-bridge-v3-20261128'
target = sys.argv[1]
if target == 'v3':
    sys.path.insert(0, str(V3DIR)); import bridge_v3 as M  # noqa: E402
else:
    sys.path.insert(0, str(ROOT)); import bridge_v3_1 as M  # noqa: E402
sys.modules['bridge_v3'] = M
src_path = V3DIR / 'test_bridge_v3.py'; src = src_path.read_text()
print('test file sha256', hashlib.sha256(src.encode()).hexdigest(), 'target', target, 'BANK size', sum(map(len, M.BANK.values())))
out = ROOT / 'results' / f'rerun_{target}'; out.mkdir(parents=True, exist_ok=True)
g = {'__name__': '__main__', '__file__': str(out / 'test_bridge_v3.py')}
exec(compile(src, str(src_path), 'exec'), g)
