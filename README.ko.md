# TennisCast AI

**Automated Tennis Commentary Using Fine-Tuned Multimodal LLMs** — 미세조정한 멀티모달 LLM으로 만드는 테니스 자동 해설

*12 GB GPU 한 장에서 Qwen3-VL-4B를 QLoRA로 학습해 테니스 영상을 인식하고, 규칙 기반 한국어 해설과 웹 서비스로 전체 경기 영상을 포인트별 해설 타임라인으로 만든 프로젝트*

[English README](README.md)

학부 LLM 수업 프로젝트(2026-11-13 ~ 12-05)의 연구·구현 기록이다. 저장소에 들어 있는 것:
- 실제로 실행한 코드
- 집계 결과
- 실패한 실험을 포함한 의사결정 근거

영상·프레임·라벨·모델 가중치는 **포함하지 않는다**([데이터와 모델 라이선스](#데이터와-모델-라이선스)).

| | |
|---|---|
| **문제** | 테니스 중계 영상에서 *누가 서브했고, 몇 번 쳤고, 어떻게 끝났고, 누가 이겼는지*를 사실을 지어내지 않고 한국어로 말한다. |
| **접근** | QLoRA로 학습한 비전-언어 모델이 포인트마다 5항목 JSON을 낸다. 결정적 생성기가 그 항목만으로 한국어 문장을 만든다. |
| **최종 시스템** | **Qwen3-VL-4B-Instruct + QLoRA 어댑터 `B_s42_e2`**(TennisVL 6,442클립) + **규칙 기반 해설 생성기 v2**. 로컬 웹 서비스에서 업로드 → 포인트 분할 → 추론 → 해설 → 타임라인까지 처리한다. |
| **독립 평가** | **test-B**(380클립, 19경기, 1회 평가)에서 득점자 Macro-F1이 이전 모델 r1 대비 **0.627 → 0.713**이다(+0.086, 95% CI [0.037, 0.140], McNemar p = 0.029). 서버 식별 0.997. |
| **서비스 검증** | **343 MB 전체 경기 영상**(679초)을 **426초**에 처리했다. 51포인트를 분할했고 **51/51 처리, 시스템 실패 0건**이다. 최대 GPU 메모리 4.5 GiB, 최대 서버 RAM 2.3 GiB. 처리 성공률이며 예측 정확도가 아니다. |
| **연구 확장** | 별도 기술 인식 어댑터(6종)가 **Macro-F1 0.53, 정확도 0.58**을 기록했고, 사전 등록 기준 S1–S4를 모두 통과했다. 절대 성능이 낮아 **서비스에는 적용하지 않았다**. |
| **상태** | 연구 프로토타입. 사후 처리이며 **실시간이 아니다**. 공개 데모 없음. |

---

## 목차

1. [프로젝트 개요](#프로젝트-개요)
2. [시스템 구조](#시스템-구조)
3. [데이터셋](#데이터셋)
4. [모델 학습](#모델-학습)
5. [실험 결과](#실험-결과)
6. [기술(샷 종류) 인식](#기술샷-종류-인식)
7. [웹 서비스](#웹-서비스)
8. [기술적 문제와 해결](#기술적-문제와-해결)
9. [한계와 향후 과제](#한계와-향후-과제)
10. [기술 스택](#기술-스택)
11. [설치와 사용](#설치와-사용)
12. [저장소 구조](#저장소-구조)
13. [연구 타임라인](#연구-타임라인)
14. [참고문헌](#참고문헌)
15. [데이터와 모델 라이선스](#데이터와-모델-라이선스)
16. [감사의 말](#감사의-말)

## 프로젝트 개요

**배경**
- 처음에는 2B VLM으로 포핸드 동작을 자유롭게 설명하게 했다.
- 그런데 다음과 같은 확신에 찬 오류가 계속 나왔다:
  - 보이지 않는 라켓-공 접촉을 주장했다.
  - 같은 말을 반복했다.
  - 한자가 섞였다.
  - 선수 위치를 틀렸다.
- 11-19에 주제를 경기 해설로 바꾼 뒤에는 사실 오류가 가장 큰 위험이 됐다. 누가 서브했는지, 누가 이겼는지가 틀리면 안 된다.

**문제**
- 자유 생성은 문장은 자연스럽지만 사실을 믿을 수 없다.
- 학습하지 않은 Qwen3-VL-4B는 거의 상수에 가까운 답을 냈다(§5.1).

**목표**
1. 포인트마다 확인할 수 있는 사실 5개를 인식한다.

   | 항목 | 값 |
   |---|---|
   | `server` | 위쪽 / 아래쪽 선수(화면 위치) |
   | `point_winner` | 위쪽 / 아래쪽 선수 |
   | `shot_count` | 서브 포함 타구 수(12 이상은 12) |
   | `last_shot` | 서브 / 포핸드 / 백핸드 |
   | `end_phase` | 서브 종료(에이스·더블폴트·리턴 실패) 또는 랠리 종료 |

2. 인식한 것만 말하는 한국어 해설을 만든다.
3. 실제 전체 경기 영상 처리 전 과정을 RTX 4070 12 GB 한 장에서 돌린다.

**최종 결과**
- 인식 모델 `B_s42_e2`: 학습 전에 정한 규칙으로 고르고, test-B에서 1회 평가했다.
- 해설 생성기 v2: 36문형 중 결정적으로 고르고, 문장을 다시 읽어 사실을 검사한다.
- 로컬 웹 서비스가 지원하는 기능:
  - 포인트 영상 업로드
  - 전체 경기 업로드(최대 10 GB 청크 스트리밍)
  - 자동 포인트 분할
  - 포인트별 분석
  - 한국어 해설과 브라우저 음성
  - 영상과 동기화된 타임라인
  - JSON·텍스트 다운로드

예시(`bridge_v2`의 실제 출력, 입력 `server=아래쪽, winner=위쪽, shots=7, end=랠리`):

```
Player B 선수의 서브로 시작된 7구 랠리, 마지막에 Player A 선수가 포인트를 가져갑니다.
```

## 시스템 구조

```mermaid
flowchart LR
    A[영상 업로드<br/>포인트 ≤ 200 MB<br/>전체 경기 ≤ 10 GB, 10 MB 청크] --> B[자동 포인트 분할<br/>프레임별 HSV 히스토그램 + 코트 점수<br/>ZA / AF v2 규칙]
    B --> C[프레임 추출<br/>길이에 따라 8 / 12 / 16장<br/>긴 변 640 px]
    C --> D[Qwen3-VL-4B-Instruct NF4<br/>+ QLoRA B_s42_e2<br/>비전 인코더 고정]
    D --> E{{5항목 JSON<br/>server · shot_count · last_shot<br/>end_phase · point_winner}}
    E --> F[규칙 기반 한국어 생성기 v2<br/>검증 → 문형 선택 → 사실 재확인]
    F --> G[해설 + 브라우저 음성<br/>timeline.json · result.json · commentary.txt]
    E -. 서버·득점자 없음 .-> H[보류: 문장 없음]
```

- **인식과 문장 생성의 분리.** 인식(GPU)과 문장 생성(CPU, 결정적)은 일부러 분리했다. 둘을 함께 학습한 M1(§5.4)에서는 인식이 나빠졌다.
- **선수 이름과 득점 원인.** 선수 이름은 영상이 아니라 메타데이터에서 온다. 득점 원인(에이스·아웃·네트)은 항목에 없어서 말하지 않는다.
- **상세:**
  - 생성기 내부: [docs/architecture.md](docs/architecture.md)
  - 서비스·API·검증: [docs/web_service.md](docs/web_service.md)

## 데이터셋

| 데이터 | 규모 | 역할 | 최종 모델 학습에 사용? |
|---|---|---|---|
| 자체 경기 포인트 M01–M04 (+ ADD) | 18 → 46 | 프롬프트·파이프라인 평가, 초기 QLoRA | 아니오 |
| ZA(즈베레프–알카라스) | 80포인트 | 자체 데이터 QLoRA 개발, 1세트는 웹 리허설 | 아니오 |
| AF(알카라스–프리츠) | 128 라벨, 122 고정 | 자체 데이터 모델 1회 평가, 전체 경기 서비스 검증 | 아니오 |
| TennisVL 학습, r1 / A | 3,113클립 | 11월 모델 r1 | (이전 모델) |
| **TennisVL 학습, B** | **6,442클립**(경기당 최대 40) | **최종 모델 B_s42_e2** | **예** |
| TennisVL 검증 340 / **val-B 680** | 17경기 | 모델 선정 전용 | 아니오 |
| TennisVL "공식 테스트 380" | 19경기 | r1의 1회 평가(11-29) | 아니오 |
| **test-B 380** | 같은 19경기의 **다른 클립** | **B_s42_e2의 1회 평가(12-04)** | 아니오 |
| 기술 라벨 검수 | 117 + 21항목, 39경기 | 기술 인식 연구의 라벨 품질 확인 | — |
| 기술 TC/TS | 학습 898 / 평가 240 | 별도 기술 어댑터 | 아니오(별도 모델) |

**자체 데이터와 도구**
- 라벨은 직접 만든 웹 도구로 만들었다.
  - `project/semiauto-commentary/`: 포인트 검수, 이벤트 수정, ZA·AF 라벨링
  - `technique_1205/review_web/`: 블라인드 기술 검수
- 저장된 라벨에는 모두 같은 검수자 ID 1개가 기록돼 있다.

**TennisVL**
- TennisExpert 프로젝트(Liu et al., 2026)의 데이터다.
- 5항목은 TennisVL 메타데이터에서 변환했다.
- 이전에 기술형 주석과 대조한 일치율은 서버 100%, 득점자 92.4%, 타구 수 85%였다.

**해설을 학습하지 않은 이유** *(2026-12-10 최종 발표 후 보완)*
- **실제 해설자의 해설은 학습하지 않았다.** 최종 모델은 5항목 JSON만 학습한다. 한국어 문장은 규칙 생성기가 만든다.
- **TennisVL 영어 참조 해설(`commentary_en`)을 쓰지 않은 이유**
  - 이 해설은 LLM이 중계 음성 전사, 타구 기록, 경기 메타데이터를 종합해 만든 영어 문장이다.
  - 사람이 확인하지 않은 키워드 추정으로는 학습 클립의 93.2%가 영상 프레임에 보이지 않는 이름·점수·통계·심리를 언급한다.
  - 영상만 보는 모델에 이것을 학습시키면 그런 내용을 지어내도록 배울 가능성이 크다. *(설계 해석이며 직접 실험하지는 않았다.)*
- **5항목을 고른 이유**
  - 원시 주석에서 신뢰할 수 있게 유도된다.
  - 영상으로 판단할 수 있다.
  - 자동으로 채점할 수 있다.
- **단계를 나눈 이유:** 문장의 모든 사실을 예측 항목 하나로 거슬러 올라가 확인할 수 있고, 자주 틀리는 항목은 문장에서 뺄 수 있다.
- **M1은 참조 해설 실험이 아니다.** M1(§5.4)은 JSON과 *규칙으로 만든 한국어* 해설을 함께 학습했다. 득점자 정확도가 떨어졌고, 이는 단계를 분리하는 구조를 뒷받침한다.
- **한계**
  - 시스템은 사실 한 문장만 말한다.
  - 득점 원인, 기술, 전술, 점수 맥락은 말하지 않는다.
  - 전문가 수준이라고 주장하지 않는다.
- 상세
  - [dataset_history.md §6](docs/research/dataset_history.md#6-why-the-english-reference-commentary-was-not-a-training-target)
  - [final_model.md §7](docs/final_model.md#7-design-rationale-recognition-first-rule-based-wording): 참조 해설의 향후 활용 방향 포함

**누출 방지**
- 모든 분할은 **경기 단위**다. 학습과 val-B/test-B 사이에 클립·경기 겹침이 0이다(`scripts/pre_test/leak_check.py`).
- test-B 정답은 12월 학습 전에 읽기 전용으로 봉인했고, 1회만 평가했다.
- **선수는 겹친다.** 테스트 선수는 모두 학습에도 나오므로, 이 평가는 새 포인트·새 경기에 대한 것이지 처음 보는 선수에 대한 것이 아니다.

더 보기: [데이터 이력](docs/research/dataset_history.md), [라벨링 이력](docs/research/labeling_history.md), [final_model.md §1](docs/final_model.md)

## 모델 학습

**Qwen3-VL-4B를 고른 이유**
- 4비트로 12 GB GPU에서 추론과 학습이 모두 된다.
- 2B(1단계)는 환각이 심했다.
- **8B는 같은 설정으로 학습할 수 없었다.** 모델을 만드는 단계에서 CUDA OOM이 났다. 추론은 됐다(7.36 GiB, 5.57 s/클립)([final_model.md §5.1](docs/final_model.md)).
- 같은 데이터로 **2B와 4B를 비교하지는 않았다.**

**학습 설정**(r1과 B 동일, 학습 데이터만 다름)

| 항목 | 값 |
|---|---|
| 기반 모델 | `Qwen/Qwen3-VL-4B-Instruct`, revision `ebb281ec` |
| 양자화 | 4비트 NF4(bitsandbytes), 이중 양자화, bf16 연산 |
| LoRA | r = 16, α = 32, dropout 0.05. 언어 모델 전 층의 q/k/v/o/gate/up/down(252개 모듈). 비전 인코더 고정 |
| 옵티마이저 | AdamW, lr 1e-4, 배치 1클립 × 누적 4, grad-norm 1.0, seed 42, 2 epoch |
| 프레임 | 길이에 따라 8/12/16장, 긴 변 640 px |
| 출력 | 5항목 JSON 한 줄 |
| 하드웨어 | RTX 4070 12 GB 1장. `expandable_segments`, backward마다 `empty_cache`, 학습 중 11 GiB 감시 |

| 학습 | 클립 | step | 시간 | 최대 예약 메모리 |
|---|---|---|---|---|
| r1(11월) | 3,113 | 1,558 | 3.1 h | 11.59 GB* |
| **B_s42(12월)** | **6,442** | **3,222** | **6.6 h** | **10.81 GiB** |

\* 11월 기록 단위(GB)다.

![B_s42_e2 학습 손실](results/figures/b_s42_e2_training_loss.png)

*B_s42_e2의 optimizer step별 학습 손실. 학습 손실만 기록했고, 선정에는 val-B 과제 지표를 썼다. 11월 손실 그래프: [`training_loss.png`](results/figures/training_loss.png)*

**r1에서 B까지**
- **11월(라벨·입력 쪽 시도).** r1의 "서버 득점" 편향을 줄이려고 득점자 균형 샘플링, 끝부분 프레임, 라벨 정제(S2), 조밀 샘플링을 시도했다. 모두 실패하거나 오류의 방향만 바꿨다.
- **12월(데이터 규모).** 학습 전에 정한 규칙으로 경기당 데이터를 늘리는 효과를 시험했다.
  - 주지표: 득점자 Macro-F1
  - 개선 인정 조건: 차이가 0.059를 넘고 CI 하한이 0보다 커야 한다.

| 학습 | 클립 | val-B 득점자 MF1 | r1 대비 |
|---|---|---|---|
| r1 = A_s42_e2 | 3,113 | 0.625 | — |
| A_s43_e2(seed 43) | 3,113 | 0.566 | −0.059 |
| **B_s42_e2** | 6,442 | **0.704** | **+0.079 [0.037, 0.119]**, 규칙을 충족한 유일한 후보 |
| B_s43_e2(seed 43) | 6,442 | 0.680 | +0.055(임계 미달) |
| D_s42_e1 | 21,236(1 epoch) | 0.642 | +0.017 |

**해석**
- seed만 바꿔도 Macro-F1이 약 0.06 움직인다. 그래서 **안정성은 주장하지 않는다.**
- 데이터를 두 배로 늘리자 두 seed 모두 좋아졌지만, 규칙을 넘은 것은 seed 42뿐이다.
- 상세: [docs/final_model.md](docs/final_model.md)

## 실험 결과

### 5.1 파인튜닝 효과(val-B 680)

![val-B 전후](results/figures/val_b_finetune_before_after.png)

| 항목 | 미학습 Qwen3-VL-4B | B_s42_e2 |
|---|---|---|
| 서버 | 0.610 | 0.994 |
| 득점자 Macro-F1 | 0.478 | 0.704 |
| 타구 수 정확 | 0.063 | 0.700 |

- 미학습 모델은 거의 상수로 답했다. 680개 중 680개에 타구 수 12, 674개에 백핸드라고 답했다.
- QLoRA는 출력 형식과 인식 가능한 사실 대부분을 학습시켰다.

### 5.2 test-B: 최종 모델 대 이전 모델(1회 평가, 12-04)

![test-B](results/figures/test_b_r1_vs_b_s42_e2.png)

| 지표(test-B 380클립, 19경기) | r1_e2(이전) | **B_s42_e2(최종)** |
|---|---|---|
| **득점자 Macro-F1** | 0.627 | **0.713** |
| 득점자 정확도 | 0.674 | 0.726 |
| 서버 | 0.992 | 0.997 |
| 종료 국면 | 0.918 | 0.918 |
| 타구 수 정확 / ±1 | 0.626 / 0.908 | 0.666 / 0.958 |
| 마지막 타구 Macro-F1 | 0.503 | 0.580 |
| 5항목 모두 정답 | 0.247 | 0.303 |
| 생성기 v2: 말한 사실이 모두 정답 | 0.434 | 0.511 |
| JSON 파싱 실패 | 0 | 0 |

**통계 비교**
- Macro-F1 차이: +0.086, 경기 군집 95% CI [0.037, 0.140]
- McNemar: 48 : 28, p = 0.029

**주의할 점**
- seed 1개, 1회 실행이다.
- 12-03에 test-B 최대 1클립이 노출됐을 가능성이 기록돼 있다. 그 뒤 아무것도 바꾸지 않았다.

**11월 테스트와의 관계.** 11월 r1 1회 평가는 같은 19경기의 **다른** 380클립에서 했다.
- 득점자 정확도 0.700, "항상 서버" 기준선 0.624, p = 0.003
- 결과: [docs/official_test.md](docs/official_test.md)

두 테스트셋은 서로 바꿔 쓸 수 없다.

### 5.3 Qwen3-VL-8B 실행 가능성

| | 4B(미세조정) | 8B(zero-shot) |
|---|---|---|
| 추론 메모리 / 클립당 시간 | 4.09 GiB / 3.94 s | 7.36 GiB / 5.57 s |
| 같은 설정 QLoRA(≤ 11 GiB) | 가능(10.81 GiB) | **불가, OOM** |

- 3클립 하드웨어 시험이며 모델 크기 비교가 아니다.
- 4B를 유지했다.

### 5.4 M1: JSON과 자유 해설을 한 모델로(음성 결과)

**설정**
- 사전 등록한 멀티태스크 학습이다.
- 6,226예시로 5항목 JSON과 2–4문장 해설을 함께 학습했다.

**결과**
- 해설 형식은 학습됐다(반복·잘림 0).
- **득점자 정확도는 4.1%p 떨어졌다**(CI [−8.1, −0.6], McNemar p = 0.017).
- 사전 성공 기준을 모두 충족하지 못했다.

**결정:** 인식과 문장 생성을 분리한 구조를 유지한다.

### 5.5 전체 경기 평가(12-04)

![전체 경기 득점자 대 기준선](results/figures/full_match_winner_vs_baseline.png)

| | ZA 1세트(개발용) | AF 3세트(외부 보조) |
|---|---|---|
| 처리 | 489 s 영상 → 300 s | 1,446 s 영상 → 1,303 s |
| 처리된 포인트 | 33/33 | 119/119 |
| 분할 정밀도 / 재현율 | 0.909 / 1.000 | 1.000 / 0.975 |
| 서버 / 득점자 정확도 | 1.00 / 0.70 | 1.00 / 0.723 |
| 득점자 정확도 − 항상 서버 | +0.200 | **0.000** [−0.101, 0.101] |
| 득점자 Macro-F1 − 항상 서버 | +0.337 | +0.244 [0.141, 0.340] |

- **AF와 기준선.** AF에서 득점자 정확도는 **"항상 서버" 기준선보다 낫지 않다.** Macro-F1만 높다.
- **ZA는 개발용이다.** 분할 정답이 순환 구조다.

### 5.6 한국어 해설 생성기(v1 → v2 → v3.1)

입력: 검증 340에 대한 r1 예측

| 점검 | v1 | v2 |
|---|---|---|
| 입력이 뒷받침하지 않는 표현 | 64 | 0 |
| 한 문장에 같은 선수 두 번 | 79.7% | 0% |
| 말한 사실이 모두 정답(라벨 대비) | 0.335 | 0.462 |
| 전수 입력 시험 | — | 9,216조합, 실패 0 |

**사실 보존과 사실 정확도는 다르다**
- 사실 보존은 문장이 VLM 출력을 그대로 말한다는 뜻이다.
- 사실 정확도와는 다르다. VLM이 득점자를 틀리면 문장도 틀린다.
- test-B에서 B_s42_e2 + v2 문장이 완전히 맞은 비율은 0.511이다.
- 타구 수를 빼는 정책(P1)은 0.703이지만, 그만큼 말하는 정보가 줄어든 결과다. 서비스는 P0를 유지한다.

### 5.7 인간 평가

| 평가 | 설계 | 결과 |
|---|---|---|
| A(11-28) | v1 대 v2, 40쌍, AI 보조를 받은 평가자 1명(연구자) | v2 40/40 선호, 자연스러움 2.18 → 3.95 |
| B(11-28~29, 사전 등록) | v2 대 v3.1, 108항목 × 평가자 ID 3개 | v2가 높음(v3.1 −0.364, CI [−0.481, −0.244]). **사전 기준 미충족**, Krippendorff α 0.150 |
| G2(12-05 블라인드 해제) | 자유 질문 답변, 8클립 × 5질문, 비전문가 1명, 완전 블라인드 아님 | B_s42_e2는 말한 사실이 더 정확(0.81 대 미학습 0.58)하지만 자유 질문 준수는 낮음(0–2 척도 0.90 대 1.20) |

- **G2가 보여주지 않는 것.** 전문가 수준의 해설 능력을 보여주지 않는다.
- **구조와의 관계.** 결과는 JSON만 학습한 모델이라는 점과 맞고, 그래서 문장 생성을 규칙 기반으로 유지한다.

상세: [docs/evaluation.md](docs/evaluation.md), [docs/final_model.md §5.3](docs/final_model.md)

## 기술(샷 종류) 인식

**질문.** 5항목 모델에 없는 정보인 마지막 타구의 기술을 **별도** 어댑터가 학습할 수 있을까?

**1. 라벨 검수**
- 검수자 1명이 TennisVL 기술 라벨 117건을 블라인드로 판정하고, 불일치 21건을 다시 검수했다.
- 사전 규칙: 일치율 0.8 이상인 기술만 남긴다.
- **슬라이스는 제외했다**(블라인드 0.70, 재검수 0.75). 수정 라벨이 그라운드와 드롭샷으로 갈려 합칠 범주가 없었다.
- **로브**는 재검수와 사용자 확인 뒤 0.50 → 0.95가 됐다. 엄격하게 읽으면 0.70이다. 그래서 로브 제외 민감도 결과도 보고한다.
- 결과: **6종**

![블라인드 라벨 일치율](results/figures/technique_label_agreement_blind.png)

**2. 어떤 8장을 볼까?** 비교한 방식은 세 가지다.
- A8: 균등
- C1: 끝 − 2초 주변. TennisVL 클립은 마지막 타구 약 2초 뒤에 끝난다.
- B8: 메타 타구 시각. 진단용이다.

| | A8 | **C1** | B8 |
|---|---|---|---|
| 마지막 타구 포착(±0.12 s, 595클립) | 0.30 | **0.73** | 1.00 |
| 사람이 기술을 식별 가능(117) | 30% | **73%** | 92% |

![프레임 방식별 식별 가능성](results/figures/technique_frame_identifiability.png)

**3. TC 대 TS(사전 등록, 1회)**
- **TC**: B와 같은 학습 설정으로 C1 898클립을 새로 학습한 QLoRA 어댑터
- **TS**: 라벨만 **섞은** 동일 학습. 기술 학습과 형식 학습을 구분하기 위한 대조군이다.
- 평가: 학습과 겹치지 않는 경기의 240클립(기술당 40)

![TC/TS Macro-F1](results/figures/technique_tc_ts_macro_f1.png)

| 시스템 | 입력 | 정확도 | Macro-F1 [95% CI] |
|---|---|---|---|
| 미학습 4B | C1 | 0.167 | 0.048(모두 "스매시") |
| B_s42_e2 | C1 | 0.150 | 0.060 |
| TS(라벨 섞음) | C1 | 0.167 | 0.048(모두 "발리") |
| TC | A8 | 0.321 | **0.253** |
| **TC** | **C1** | **0.579** | **0.533** [0.468, 0.586] |
| TC | B8(진단용) | 0.621 | 0.579 |

- **입력 효과.** 같은 TC 어댑터에서 입력만 A8 → C1로 바꾸면 Macro-F1이 0.25 → 0.53이 된다.
- **사전 기준:**

  | 기준 | 요구 | 값 | 판정 |
  |---|---|---|---|
  | S1 | TC − 최고 zero-shot ≥ 0.15, CI > 0 | +0.474 [0.405, 0.530] | 통과 |
  | S2 | TC − TS ≥ 0.15 | +0.486 | 통과 |
  | S3 | 발리·스매시 Recall ≥ 0.5 | 0.500(경계값) / 0.925 | 통과 |
  | S4 | 모든 기술 Recall > 0, 파싱 ≥ 0.98 | 최소 0.10(로브), 1.00 | 통과 |

| TC(C1) | 서브 | 그라운드 | 발리 | 스매시 | 드롭샷 | 로브 |
|---|---|---|---|---|---|---|
| Precision | 0.69 | 0.50 | 0.41 | 0.69 | 0.56 | 0.50 |
| Recall | 0.95 | 0.30 | 0.50 | 0.93 | 0.70 | **0.10** |
| F1 | 0.80 | 0.38 | 0.45 | 0.79 | 0.62 | 0.17 |

![혼동행렬](results/figures/technique_tc_ts_confusion.png)

**판정: 연구는 성공, 서비스 적용은 NO-GO**
1. **절대 성능.** 정확도가 0.58이라 해설에 기술명을 넣으면 약 40%가 틀린다. 로브는 대부분 발리로 예측된다(21/40).
2. **입력 조건.** C1은 TennisVL 클립 절단 규칙에 기대는데, 서비스 분할기 출력에서는 확인하지 않았다. A8과 비슷한 입력이면 TC는 0.25로 떨어진다.
3. **범위.** 슬라이스 클래스가 없고, seed는 1개이며, 평가 라벨의 58%는 검수하지 않았다.

비교군이 한 답으로 붕괴해서 S1·S2 차이가 실제보다 커 보일 수 있다.

상세: [docs/shot_technique.md](docs/shot_technique.md)

## 웹 서비스

`project/inference-web-20261201/`은 Python 표준 라이브러리 HTTP 서버, OpenCV, 순수 HTML/JS로 만들었다. 127.0.0.1에만 바인딩한다.

| 기능 | 구현 |
|---|---|
| 포인트 영상 분석 | 업로드(1–90초, ≤ 200 MB) → 검증 → 프레임 → 모델 → 5항목 + v2 문장. `result.json`, `commentary.txt` 다운로드 |
| 전체 경기 업로드 | 10 MB 청크를 디스크에 스트리밍. 청크별·전체 SHA-256. ≤ 10 GB / 4시간. 형식·크기·디스크·세션 검사와 구체적 오류(413 / 415 / 400 / 429 / 507), TTL 정리 |
| 서버 영상 선택 | 승인된 폴더만, 불투명 ID로 선택(경로 입력 없음) |
| 자동 분할 | 프레임 probe(HSV 히스토그램 + 코트 점수) → ZA 또는 AF v2 규칙 자동 선택 |
| 타임라인 | 포인트별 결과, 영상 이동·동기화, 구간 편집과 재분석, `timeline.json` |
| 음성 | 브라우저 `speechSynthesis`(서버 TTS 아님) |
| 모델 | B_s42_e2를 한 번만 적재, 추론 직렬화, 전체 경기 작업은 한 번에 1개 |

**대용량 영상 검증(12-05, 실제 모델)**

| 단계 | 결과 |
|---|---|
| 343 MB 영상(679초) 청크 업로드 | 3.6 s, SHA-256 일치 |
| 분할 → 추론 → 타임라인 | **426 s**. 51포인트, **51/51 처리, 시스템 실패 0건**, 해설 51개 |
| 2 GB 파일 | **업로드 세션 생성만 허용(201)한 뒤 취소했다.** 2 GB 파일을 실제로 전송·처리하지는 않았다 |
| 11 GB / `.txt` / 0바이트 | 413 / 415 / 400, 구체적 문구 |
| 소용량 포인트 전후 확인 | 정상(15.1 s, 6.0 s) |
| 최대 메모리 | GPU 4.5 GiB, 서버 RSS 2.3 GiB |

- **처리 성공은 정확도가 아니다.** "51/51"은 처리 성공 수다. 이 경기는 정답이 없어서 예측 정확도는 알 수 없다.
- **화면 캡처는 넣지 않았다.** 서비스 화면에는 이용 권한이 확인되지 않은 방송 프레임이 나온다.

상세: [docs/web_service.md](docs/web_service.md), 원자료 [`results/metrics/web_large_video_verification_1205.json`](results/metrics/web_large_video_verification_1205.json)

## 기술적 문제와 해결

| 문제 | 무슨 일이 있었나 | 어떻게 했나 |
|---|---|---|
| **12 GB GPU** | 4B를 16프레임으로 학습하면 한계에 가까웠다. 8B는 학습할 수 없었다 | NF4 + 언어 모델에만 LoRA, 비전 인코더 고정, 클립마다 `empty_cache`, `expandable_segments`, 11 GiB 감시. 프레임은 16장 × 640 px로 제한하고 4B를 유지했다 |
| **라벨 불일치** | TennisVL 기술 라벨의 블라인드 일치율이 로브 0.50, 슬라이스 0.70이었다. 득점자 라벨은 기술형 주석과 7.6% 달랐다 | 0.8 사전 규칙을 둔 블라인드 사람 검수로 슬라이스를 제외하고, 로브는 민감도 분석과 함께 유지했다. 11월에는 S2 라벨 정제 학습을 했다 |
| **특정 클래스 편중** | 미학습 4B는 상수로 답했다. r1은 "서버 득점"을 79% 예측했다(정답 67%). 백핸드는 A_e2·B_e1이 한 번도 예측하지 않았고 B_e2는 과다 예측했다. zero-shot 기술 인식은 240개 모두 한 기술로 답했다 | 정확도 대신 Macro-F1로 선정하고, 모든 비교에 "항상 서버" 기준선을 뒀다. 라벨 섞음 대조군(TS)으로 형식 학습과 내용 학습을 구분했다 |
| **프레임 추출 방식** | 균등 8장에서는 70%의 클립에서 타구 순간이 빠졌다 | 방식별 포착률과 사람 식별 가능성을 측정했다. 기술 인식에는 C1을 쓰고, 5항목 모델과 분리했다 |
| **전체 경기 `ImportError`** | 포인트 추론을 한 번이라도 한 뒤에는 모든 전체 경기 작업이 `cannot import name 'court_score' from 'extract_frames'`로 실패했다. 처음에는 "200 MB 이상 실패"로 보고됐다 | 원인은 `extract_frames.py`라는 같은 이름의 모듈 2개였다. 모델 적재가 TennisVL 스크립트 폴더를 `sys.path` 맨 앞에 넣었다. 크기와는 무관했다(79 MB도 실패). 수정: `match_analysis.py`의 함수 1개가 의도한 파일을 경로로 적재한다. 같은 실패 순서를 343 MB 영상으로 재현해 검증했다([상세](docs/web_service.md#3-bug-fix-importerror-on-full-match-analysis-dec-5)) |

전체 목록: [docs/research/failures_and_fixes.md](docs/research/failures_and_fixes.md)

## 한계와 향후 과제

**한계**
- **득점자·타구 수**
  - test-B 득점자 정확도는 0.726이다.
  - AF에서는 정확도가 "항상 서버" 기준선과 같다.
  - ZA 타구 수 정확도는 0.21이다.
  - 테스트 선수는 모두 학습에도 나온다.
- **기술 인식**: 그라운드 Recall 0.30, 로브 0.10이고 슬라이스 클래스가 없다. TC 모델은 **서비스에 쓰지 않는다**.
- **일반화**
  - 분할은 중계 2개에서만 검증했다.
  - 모델마다 seed가 1개이고, 같은 설정의 두 번째 seed는 선정 규칙을 넘지 못했다.
- **실시간 아님**
  - 679초 영상이 업로드 뒤 약 426초 걸린다.
  - 음성은 브라우저 TTS다.
  - ffmpeg이 없어 변환하지 않는다.
  - 끝까지 처리한 가장 큰 파일은 343 MB다.
- **인간 평가**: A와 G2는 평가자 1명이고, B는 일치도가 낮다.

전체: [docs/limitations.md](docs/limitations.md)

**향후 과제**
1. 선수·중계가 겹치지 않는 평가와 seed 추가
2. 서비스 분할기가 "끝 − 2초" 시각을 유지하는지 확인. 그 뒤에야 정밀도가 높은 기술(서브·스매시)만 노출하는 방안을 검토한다
3. 득점자 판단에 점수판 OCR이나 공 추적 결합
4. 독립 전문가 평가자로 해설 품질 평가
5. 스트리밍 파이프라인(지금은 사후 처리만 있다)

## 기술 스택

| 영역 | 사용한 것 |
|---|---|
| 모델·학습 | Qwen3-VL-4B-Instruct. PyTorch 2.14.1(CUDA 12.6), Transformers 5.22.2, PEFT 0.21.3(LoRA), bitsandbytes 0.50.2(NF4), Accelerate 1.15.0 |
| 영상·데이터 | OpenCV, NumPy, Python 표준 라이브러리(`json`, `csv`, `hashlib`, `statistics`) |
| 통계·그림 | 경기 군집 bootstrap, exact McNemar(직접 구현), Matplotlib |
| 웹 | Python `http.server`(`ThreadingHTTPServer`), 순수 HTML / CSS / JavaScript, Web Speech API(`speechSynthesis`) |
| 하드웨어 | NVIDIA RTX 4070 12 GB 1장(Ubuntu 서버). 1단계는 RTX 4060 8 GB 노트북 |
| 보조 실험(최종 시스템 아님) | RapidOCR(점수판), MediaPipe / YOLO(자세). 별도 환경 |

## 설치와 사용

```bash
conda create -n tennis-vlm python=3.11 -y && conda activate tennis-vlm
# 드라이버에 맞는 CUDA 빌드 torch/torchvision을 먼저 설치(연구에서는 cu126), 그다음:
pip install -r requirements.txt
```

**필요한 것**
- **GPU:** 학습과 VLM 추론에는 약 12 GB의 NVIDIA GPU가 필요하다.
- **CPU만:** 생성기·통계·그림은 CPU로 충분하다.
- **포함되지 않은 것:** 데이터·어댑터·영상은 이 저장소에 없다.

**저장소만으로 실행되는 CPU 점검**(이번 업데이트 때 다시 실행함, [검증](#이번-업데이트-검증) 참고):

```bash
python project/experiments/tennisvl-commentary-bridge-v2-20261128/test_bridge_v2.py   # v2, 입력 9,216조합
python project/experiments/commentary-bridge-tvl-20261128/test_bridge.py              # v1 단위 시험
```

```python
# CPU: 5항목으로 문장 하나 생성
import sys; sys.path.insert(0, "project/experiments/tennisvl-commentary-bridge-v2-20261128")
import bridge_v2
r = bridge_v2.bridge_v2({"server": "아래쪽", "point_winner": "위쪽", "rally_count": 7,
                         "serve_or_rally": "랠리 종료",
                         "players": {"위쪽": "Player A 선수", "아래쪽": "Player B 선수"}}, seed_key="demo")
print(r["text"])   # Player B 선수의 서브로 시작된 7구 랠리, 마지막에 Player A 선수가 포인트를 가져갑니다.
```

**GPU 파이프라인과 웹 서비스(연구 서버에서 실행한 방식).** TennisVL 데이터, 학습한 어댑터, 원래 폴더 구조가 필요하다. `TENNIS_WORKSPACE`를 설정한다([docs/reproducibility.md](docs/reproducibility.md)).

```bash
# B 학습(수정하지 않은 r1 train.py를 감싼다. 데이터 준비는 B/scripts/prepare_B.py)
cd project/experiments/addl-research-20261201/B
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I -B scripts/run.py train --tag B_s42 --epochs 2 --sampler natural --seed 42

# 웹 서비스(설정: backend "qwen" + adapter 경로, 또는 GPU 없이 화면만 보려면 backend "mock")
cd project/inference-web-20261201
python -I -B infer_server.py --config config_final_test.json     # 그다음 http://127.0.0.1:<port>/
```

- `config_final_test.json`은 12-04에 쓴 설정이다. 경로는 `$TENNIS_WORKSPACE`로 바꿔 두었으니 `adapter`, `jobs_dir`, `port`를 환경에 맞게 고친다.
- 이 명령들은 이번 저장소 업데이트 때 다시 실행하지 **않았다**(GPU 미사용).

## 저장소 구조

```
tennis-ai-commentary/
├── README.md / README.ko.md
├── requirements.txt
├── configs/                      # 11월 실행 설정(r1, S2, balanced_pw, endfocus, smoke, 공식 테스트)
├── project/                      # 원래 프로젝트 루트에서 복사한 코드(import가 되도록 날짜 폴더명 유지)
│   ├── experiments/              # 날짜별 실험 폴더(코드만)
│   │   ├── tennisvl-qlora-20261128/          # r1·B·TC가 쓴 train.py / evaluate.py
│   │   ├── tennisvl-commentary-bridge-v2-20261128/   # 생성기 v2(최종)
│   │   ├── addl-research-20261201/           # 12월: 프로토콜, 규모 실험, 선정, test-B, M1, 기술 검수, TC/TS, 서비스 검증
│   │   └── qwen8b-prep-20261202/             # 12월: 8B 실행 가능성
│   ├── inference-web-20261201/   # 12월: 웹 서비스(서버, 업로드, 분할, 타임라인, 화면, 시험)
│   ├── semiauto-commentary/      # 라벨링·검수 웹 시스템
│   └── service-demo-*/, match-*/, rally-*/, comparisons/, backups/, thesis-final-results-20261129/
├── prior-work/                   # 1–2단계: Windows Qwen3-VL-2B, 4B 추론, 영상 감사
├── results/
│   ├── metrics/                  # 집계 지표(클립 단위 라벨·평가자 메모 없음)
│   ├── figures/                  # README 그림
│   └── make_figures.py
├── docs/
│   ├── final_model.md            # 12월: 데이터 규모, 선정, test-B, 8B, M1, G2, 전체 경기 평가
│   ├── shot_technique.md         # 12월: 라벨 검수, 프레임 방식, TC/TS, S1–S4, NO-GO
│   ├── web_service.md            # 12월: 서비스 구조, 검증, ImportError 수정
│   ├── architecture.md, evaluation.md, official_test.md, limitations.md, reproducibility.md, code_index.md, ai_assistance.md
│   └── research/                 # 타임라인, 데이터, 라벨링, 실험, 실패, 결정, 모델 선정
└── tests/run_cpu_checks.sh       # CPU 점검
```

기능별 파일 위치: [docs/code_index.md](docs/code_index.md)

## 연구 타임라인

| 날짜(2026, KST) | 내용 |
|---|---|
| 11-13~15 | Windows: 포핸드 클립으로 Qwen3-VL-2B QLoRA |
| 11-17 | 서버(RTX 4070 12 GB), Qwen3-VL-4B NF4 추론 |
| 11-19 | 주제를 경기 해설로 전환 |
| 11-20~26 | 자체 데이터: 18 → 46포인트, ZA 80, AF 128(122 고정). 초기 QLoRA. 서버 득점 편향 발견 |
| 11-27~28 | TennisVL QLoRA r1과 변형. 생성기 v1 → v2 → v3.1. 인간 평가 A·B |
| 11-29 | r1 + v2 고정, 공식 테스트 380 1회 |
| 12-01 | 평가 프로토콜 고정·test-B 봉인. 청크 업로드 추론 웹 서비스 |
| 12-02~03 | 데이터 규모 실험(A / B / D, seed 2개), 8B 실행 가능성 |
| **12-04** | **B_s42_e2 승인, test-B 1회(MF1 0.627 → 0.713)**. M1 음성 결과. 전체 경기 평가 ZA / AF |
| 12-05 | 기술 검수(117 + 21), TC/TS(S1–S4 통과, 서비스 NO-GO), G2 블라인드 해제, ImportError 수정과 343 MB 검증 |

- **날짜 출처.** 연구 중에는 Git 대신 날짜 폴더와 SHA-256 목록으로 버전을 관리했다. 날짜는 로그 기준이며, 이 저장소의 커밋 날짜는 연구 날짜가 아니다.
- **전체 연대기:** [docs/research/timeline.md](docs/research/timeline.md)

## 참고문헌

1. Z. Liu et al. *TennisExpert: Towards Expert-Level Analytical Sports Video Understanding.* arXiv:2603.13397, 2026. TennisVL 데이터(이 프로젝트의 학습·테스트 데이터).
2. Qwen Team. *Qwen3-VL Technical Report.* arXiv:2511.21631, 2025. 기반 모델.
3. T. Dettmers, A. Pagnoni, A. Holtzman, L. Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023, arXiv:2305.14314.
4. E. J. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022, arXiv:2106.09685.
5. H. Mkhallati, A. Cioppa, S. Giancola, B. Ghanem, M. Van Droogenbroeck. *SoccerNet-Caption: Dense Video Captioning for Soccer Broadcasts Commentaries.* arXiv:2304.04565, 2023. 관련 연구.
6. J. Rao, H. Wu, C. Liu, Y. Wang, W. Xie. *MatchTime: Towards Automatic Soccer Game Commentary Generation.* arXiv:2406.18530, 2024. 관련 연구.

TennisExpert 논문 수치와는 직접 비교하지 않는다. 과제(5항목 추출)와 분할이 다르다.

## 데이터와 모델 라이선스

- **데이터·가중치 없음.** 영상·프레임·라벨·TennisVL 파일·LoRA 어댑터·모델 가중치는 이 저장소에 없다.
- **TennisVL**
  - 논문 부록에 학술 연구 전용이라고 적혀 있다.
  - 정식 라이선스 파일은 찾지 못했고, 중계 영상의 권리는 명시되지 않았다.
  - 데이터는 저자에게서 그 조건에 따라 받는다.
- **방송 영상.** 자체 데이터(ZA, AF, M01–M04)에 쓴 방송 영상은 제3자 저작물이다. 재배포하지 않으며, **이 영상이 들어간 화면 캡처도 넣지 않았다.**
- **Qwen3-VL.** 가중치는 모델 허브의 라이선스를 따른다.
- **코드 라이선스는 아직 정하지 않았다.** `LICENSE` 파일을 추가하기 전까지 어떤 라이선스도 부여하지 않는다.

## 감사의 말

- **모델·라이브러리·데이터:** Qwen3-VL(Qwen 팀). Hugging Face Transformers, PEFT, bitsandbytes, Accelerate. TennisVL / TennisExpert 저자.
- **AI 코딩 도구**
  - 코드의 상당 부분은 저자의 지시 아래 OpenAI Codex(11-17~21)와 Claude Code(11-21~12-05)로 작성했다.
  - 연구 결정, 라벨링, 승인, 최종 선택은 저자가 했다.
  - 상세: [docs/ai_assistance.md](docs/ai_assistance.md)
- **배경:** 학부 LLM 수업 프로젝트

### 이번 업데이트 검증

2026-12-05 연구 서버에서 CPU로만 실행했다.

| 점검 | 결과 |
|---|---|
| 모든 `.py` 파일 문법 | 421개, 오류 0 |
| 생성기 v1 단위 시험 | 11/11 OK |
| 생성기 v2 전수 시험 | ALL PASS, 실패 0, 문형 36 |
| 생성기 v3 전수 시험 | ALL PASS |
| 추가 파일의 비밀정보·경로·계정 ID 검사 | 0건(상대 경로 `data/`만) |

다시 실행하지 않은 것: GPU 학습, 추론, 웹 서비스. 이 결과들은 12월 실행 기록과 `results/metrics/` 파일에서 왔다.

### 발표 후 문서 보완 (2026-12-10)

- 해설을 학습하지 않은 설계 근거를 추가했다.
  - 이 README의 *데이터셋*
  - [dataset_history.md §6](docs/research/dataset_history.md#6-why-the-english-reference-commentary-was-not-a-training-target)
  - [final_model.md §5.2 주석과 §7](docs/final_model.md#7-design-rationale-recognition-first-rule-based-wording)
- 문서만 수정했다.
  - 코드, 데이터, 모델, 보고된 수치는 바꾸지 않았다.
  - 학습, 추론, GPU 실행은 하지 않았다.
- 인용한 사실은 연구 서버의 연구 기록과 학습 코드로 확인했다.
