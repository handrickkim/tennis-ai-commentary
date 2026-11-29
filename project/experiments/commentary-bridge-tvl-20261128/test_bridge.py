"""bridge.py 최소 단위 테스트(정상·오류 입력). 실행: python -m unittest -v test_bridge"""
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bridge as B  # noqa: E402

P = {'위쪽': '즈베레프', '아래쪽': '알카라스'}


class TestBridge(unittest.TestCase):
    def test_normal_rally(self):
        r = B.bridge({'server': '아래쪽', 'point_winner': '위쪽', 'rally_count': 5, 'last_shot': '포핸드', 'serve_or_rally': '랠리 종료', 'players': P})
        self.assertEqual(r['route'], 'rule_5field'); self.assertEqual(r['check']['verdict'], 'pass')
        self.assertIn('5구', r['text']); self.assertIn('즈베레프', r['text']); self.assertIn('포핸드', r['text'])
        for w in B.FINISH_WORDS: self.assertNotIn(w, r['text'])

    def test_one_shot_point_no_finish_word(self):
        r = B.bridge({'server': '위쪽', 'point_winner': '위쪽', 'rally_count': 1, 'last_shot': '서브', 'serve_or_rally': '서브 종료', 'players': P})
        self.assertEqual(r['check']['verdict'], 'pass'); self.assertIn('1구', r['text'])
        self.assertNotIn('에이스', r['text']); self.assertNotIn('폴트', r['text'])

    def test_twelve_plus(self):
        r = B.bridge({'server': '위쪽', 'point_winner': '아래쪽', 'rally_count': 12, 'last_shot': '백핸드', 'serve_or_rally': '랠리 종료', 'players': P})
        self.assertIn('12구 이상', r['text']); self.assertEqual(r['check']['verdict'], 'pass')

    def test_unknown_names_use_positions(self):
        r = B.bridge({'server': '위쪽', 'point_winner': '아래쪽', 'rally_count': 3, 'last_shot': '포핸드', 'serve_or_rally': '랠리 종료'})
        self.assertIn('위쪽 선수', r['text']); self.assertIn('아래쪽 선수', r['text']); self.assertEqual(r['check']['verdict'], 'pass')

    def test_conflict_count_vs_phase_drops_both(self):
        r = B.bridge({'server': '위쪽', 'point_winner': '위쪽', 'rally_count': 5, 'last_shot': '포핸드', 'serve_or_rally': '서브 종료', 'players': P})
        self.assertNotIn('rally_count', r['clean']); self.assertNotIn('serve_or_rally', r['clean'])
        self.assertFalse(any(ch.isdigit() for ch in r['text'])); self.assertTrue(any('충돌' in n for n in r['notes']))

    def test_conflict_count1_vs_forehand(self):
        r = B.bridge({'server': '위쪽', 'point_winner': '아래쪽', 'rally_count': 1, 'last_shot': '포핸드', 'serve_or_rally': '서브 종료', 'players': P})
        self.assertNotIn('rally_count', r['clean']); self.assertNotIn('last_shot', r['clean']); self.assertNotIn('포핸드', r['text'])
        self.assertEqual(r['check']['verdict'], 'pass')

    def test_invalid_count_types(self):
        for bad in (0, 13, '5', 3.0, True, -1):
            r = B.bridge({'server': '위쪽', 'point_winner': '아래쪽', 'rally_count': bad, 'players': P})
            self.assertNotIn('rally_count', r['clean'], bad); self.assertFalse(any(ch.isdigit() for ch in r['text']), bad)

    def test_missing_winner_holds(self):
        r = B.bridge({'server': '위쪽', 'rally_count': 4, 'players': P}); self.assertEqual(r['route'], 'hold')
        r = B.bridge({'server': '위쪽', 'point_winner': '가운데', 'players': P}); self.assertEqual(r['route'], 'hold')

    def test_uncertain_winner_holds_and_uncertain_count_dropped(self):
        self.assertEqual(B.bridge({'server': '위쪽', 'point_winner': '위쪽', 'uncertain': ['point_winner'], 'players': P})['route'], 'hold')
        r = B.bridge({'server': '위쪽', 'point_winner': '위쪽', 'rally_count': 7, 'uncertain': ['rally_count'], 'players': P})
        self.assertNotIn('7', r['text'])

    def test_checker_rejects_wrong_number_and_finish_words(self):
        c = {'server': '위쪽', 'point_winner': '아래쪽', 'rally_count': 5}
        self.assertEqual(B.check_text('즈베레프가 서브한 포인트에서 6구 랠리 끝에 알카라스가 포인트를 가져갑니다.', c, P)['verdict'], 'error')
        self.assertEqual(B.check_text('알카라스가 포핸드 위너로 득점합니다.', c, P)['verdict'], 'error')
        self.assertEqual(B.check_text('알카라스가 브레이크 포인트를 가져갑니다.', c, P)['verdict'], 'error')
        self.assertEqual(B.check_text('드베레프가 서브한 포인트에서 알카라스가 득점합니다.', c, P)['verdict'], 'error')
        self.assertEqual(B.check_text('즈베레프가 서브한 포인트에서 5구 랠리 끝에 알카라스가 포인트를 가져갑니다.', c, P)['verdict'], 'pass')

    def test_finish_type_routes_to_v2_only_when_valid(self):
        r = B.bridge({'server': '위쪽', 'point_winner': '위쪽', 'finish_type': '서브 에이스', 'players': P})
        self.assertEqual(r['route'], 'qlora_v2'); self.assertEqual(r['v2_input'], {'server': '즈베레프', 'point_winner': '즈베레프', 'finish_type': '서브 에이스'})
        r = B.bridge({'server': '위쪽', 'point_winner': '아래쪽', 'finish_type': '서브 에이스', 'players': P})   # 에이스인데 리시버 득점 = 모순
        self.assertEqual(r['route'], 'rule_5field'); self.assertNotIn('에이스', r['text'])
        r = B.bridge({'server': '위쪽', 'point_winner': '아래쪽', 'finish_type': '스매시', 'players': P}); self.assertEqual(r['route'], 'rule_5field')


if __name__ == '__main__':
    unittest.main()
