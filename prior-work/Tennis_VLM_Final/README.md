> **Public copy note (2026-11-29):** this README was written for the original Windows project. Files under `results/`, `adapter/`, `sft_data/` and `videos/` are not included in this repository; the training loss and config are in `results/metrics/training_loss_windows_qwen2b.csv` and `configs/windows_qwen2b_full_qlora.json` at the repository root. Links to those files were turned into plain text.

# 테니스 포핸드 동작 해설 VLM

Qwen3-VL-2B가 입력 비디오를 보고 준비, 전진 스윙, 임팩트 부근, 팔로스루를 한국어로 해설하도록 학습한다. 임팩트가 흐리면 접촉 여부의 불확실성을 명시한다.

## 데이터

`data/`에는 검증 라벨 JSON과 사용자 검수 CSV가 있다. 영상은 별도 보관한다. 프레임 시각은 각 클립 기준이며 학습 시 프레임 선택에는 사용하지 않는다. Train `#1`~`#3` 12개, Validation `#4` 5개, Test `#5` 3개로 원본 단위로 나뉜다. 테스트 3개는 `#5`의 02·04·05번이다. 트리 전체를 복사하고 영상 디렉터리만 환경에 맞게 지정한다.

`build_forehand_sft.py`는 제공된 변환기를 수정한 파일이다. CSV와 JSON의 항목, 영상 존재 및 SHA-256 중복, 분할, 필수 필드를 확인하고 UTF-8 JSONL 세 개를 생성한다. `videos`는 기본적으로 이식 가능한 파일명이다. 로컬 또는 서버에서 `--videos` 또는 `TENNIS_VIDEO_DIR`로 파일명을 해석한다. ms-swift CLI용 절대 경로 버전은 `--absolute-paths --output sft_swift`로 별도 내보낸다.

## 실행

`Tennis_VLM_Final` 폴더에서 Python 3.11의 CUDA 환경을 사용한다. Windows에서는 기존 `tennis_vlm` 환경을 활성화한다. Linux 서버에서는 먼저 `nvidia-smi`와 `torch.cuda.is_available()`로 GPU, 드라이버, 가용 메모리를 확인한 뒤 그 드라이버와 호환되는 PyTorch CUDA 빌드를 설치한다. 나머지는 `python -m pip install -r requirements.txt`로 설치한다. 모델 리비전은 코드에 고정되어 있으며 캐시에 존재하면 `--offline`으로 재현할 수 있다.

```powershell
$env:TENNIS_VIDEO_DIR = 'C:\path\to\data 영상'
python build_forehand_sft.py --videos $env:TENNIS_VIDEO_DIR
python -u train.py --smoke --offline
python -u train.py --offline
python -u evaluate.py --split test --offline
python plot_loss.py
python score.py
```

위 PowerShell 명령은 현재 저장된 어댑터를 처음부터 만든 순서다. 이번 제출본에는 어댑터가 이미 있으므로 재학습에는 별도 출력 경로를 사용한다. Ubuntu 명령은 아래에 있다.

`score.py`는 `results/test_ratings.json`의 채점 근거로 비교표를 다시 만든다. 채점 파일의 `blind_review_sha256`과 `blind_key_sha256`이 해당 응답 및 모델 대응 파일의 SHA-256과 일치해야 한다. 새 실험을 평가할 때는 평가 기준 (`results/rubric.md`, not included)에 따라 응답과 근거를 다시 채점한 뒤 대응 키를 열고 두 파일의 해시를 채점본에 기록한다. Ubuntu에서는 `sha256sum`으로 계산할 수 있다.

GPU 메모리가 부족하면 다른 GPU 작업이 끝난 뒤 같은 스모크 명령을 먼저 실행한다. 메모리가 빠듯한 경우에는 학습 시작 전에 `--frames 6 --max-side 256`처럼 영상 토큰을 줄일 수 있다. 평가 스크립트가 학습 기록에서 이 값을 읽어 두 모델에 동일하게 적용한다. 이번 실행에서는 로컬 RTX 4060 하나를 사용했다.

스모크 테스트는 훈련 영상 2개로 optimizer 업데이트를 실행하고 adapter 저장 후 재로딩하여 영상 해설을 생성한다. 전체 학습은 12개만 학습에 사용하고 Validation 5개의 정답 토큰 손실이 가장 낮은 학습 epoch의 adapter를 저장한다. `results/*_training.json`에 실제 GPU 환경, 입력 프레임 번호, 비디오 토큰 수, 시드, LoRA 설정, 손실과 GPU 메모리를 기록한다. `adapter/full`에는 LoRA 가중치와 설정이 들어간다. 원본 모델 가중치는 허깅페이스 캐시에 둔다.

로컬 기준 학습은 Windows, Python 3.11.17, PyTorch 2.14.1+cu126에서 실행했다. 320×192 프레임 8장, 배치 1과 누적 3, AdamW 및 학습률 2e-4, 시드 42를 사용했다. 언어 모델의 query/value 프로젝션 56곳에 rank 8, alpha 16, dropout 0.05를 적용했다. 전체 6에폭과 24번의 optimizer 업데이트에 약 11분이 걸렸다. PyTorch의 최대 할당 GPU 메모리는 3.90 GiB, 최대 예약은 4.71 GiB였다. 이 값은 디스플레이 및 다른 프로세스의 GPU 메모리를 제외한 학습 프로세스 측정치다.

## Ubuntu GPU 서버 재학습

프로젝트 폴더, 원래 파일명이 유지된 영상 20개, 고정 리비전의 모델 캐시를 서버에 준비한다. 서버의 Python 3.11 환경에 필요한 패키지가 이미 설치되어 있는지 확인한다. CUDA를 지원하는 PyTorch·torchvision 빌드는 서버 드라이버와 함께 확인한다. `requirements.txt`의 버전은 로컬 실행 기준이며 CUDA 휠의 빌드 태그와 설치 경로까지 고정하지 않는다.

아래는 필요한 파일과 라이브러리가 준비된 Ubuntu 환경에서 실행할 명령이다. 실제 학교 서버에서 이 절차를 실행한 기록은 없다.

```bash
cd /path/to/Tennis_VLM_Final
export TENNIS_VIDEO_DIR='/path/to/20-clips'
export HF_HOME='/path/to/existing/huggingface-cache'
export HF_HUB_OFFLINE=1
run="runs/ubuntu-$(date +%Y%m%d-%H%M%S)"
nvidia-smi
python -m pip check
python -c 'import torch, torchvision, transformers, peft, bitsandbytes, cv2; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.mem_get_info())'
python build_forehand_sft.py --videos "$TENNIS_VIDEO_DIR" --output "$run/sft_data"
python -u train.py --smoke --offline --data "$run/sft_data" --adapter-dir "$run/adapter" --results "$run/results"
python -u train.py --offline --data "$run/sft_data" --adapter-dir "$run/adapter" --results "$run/results"
python -u evaluate.py --split test --offline --data "$run/sft_data" --adapter "$run/adapter/full" --training-report "$run/results/full_training.json" --output "$run/results"
python plot_loss.py --report "$run/results/full_training.json" --output "$run/results/loss.png"
```

스모크 성공 후에 전체 학습 명령을 실행한다. `HF_HOME`은 `hub/`를 담는 기존 캐시 위치다. 고정 리비전의 스냅샷이나 참조하는 blob이 없으면 오프라인 실행은 해당 단계에서 멈춘다. Linux에서 비디오 디코딩이나 반올림이 달라질 수 있으므로 실행 후 `sampled_rgb_sha256`, 프레임 번호, 크기를 로컬 기록과 비교한다.

## 모델과 비교 방식

기존 추론 노트북에서 쓴 OpenCV 프레임 추출 및 Transformers의 비디오 텐서 전달 방식을 사용한다. 기본값은 8장의 균등 샘플과 최대 변 320픽셀이다. 라벨의 임팩트 시각을 모델에 전달하지 않는다. 4비트 NF4로 언어 모델을 불러오고 비전 인코더를 고정한다. 모델은 영상 토큰을 조건으로 어시스턴트 답변 토큰에 대해서만 손실을 계산한다. 원본과 LoRA 비교는 같은 4비트 모델에서 adapter를 껐다 켜며 동일한 전처리 텐서와 프롬프트를 사용한다. 두 조건 모두 greedy decoding, 최대 새 토큰 320개를 사용한다.

기존 단일 영상 실험은 상위 프로젝트의 `notebooks/test_vlm_video_baseline_impact208.ipynb`와 `vlm_results/qwen_forehand_video_baseline.json`에 있다. 해당 실험의 프레임 선택과 프롬프트가 이 실험과 달라, 이 프로젝트의 원본 모델 결과는 최종 Test 버전에서 새로 생성한다.

- [Qwen3-VL Transformers 공식 문서](https://huggingface.co/docs/transformers/en/model_doc/qwen3_vl)
- [PEFT 공식 양자화 학습 가이드](https://huggingface.co/docs/peft/main/en/developer_guides/quantization)
- [ms-swift Qwen3-VL 공식 가이드](https://swift.readthedocs.io/en/latest/BestPractices/Qwen3-VL-Best-Practice.html)
- [ms-swift 공식 JSONL 형식](https://swift.readthedocs.io/en/latest/Customization/Custom-dataset.html)

## 해석 범위

저장된 실행에서 Validation 정답 토큰 손실은 학습 전 2.1244, 선택한 6에폭에서 1.4642였다. Test 평균은 원본 2.67점, LoRA 4.33점이었다(12점 만점). 같은 원본의 클립 3개에 대한 Codex 1회 채점이며, 임팩트 불확실성·영상 근거·명료성 항목에는 평균 점수 변화가 없었다.

아래 파일에 실행 결과를 보관했다.

- 데이터 검증 (`results/dataset_verification.json`, not included)
- 스모크 테스트 기록 (`results/smoke_training.json`, not included)과 전체 학습 기록 (`results/full_training.json`, not included)
- 손실 그래프 (`results/loss.png`, not included)
- 테스트 비교표 (`results/test_comparison.md`, not included), 실제 해설 (`results/test_generations.json`, not included), 채점 근거 (`results/test_ratings.json`, not included)
- 발표용 요약 (`results/presentation_summary.md`, not included)
- 연구 보고서 초안 및 결과 감사 (`results/research_report_draft.md`, not included)
- 독립 평가용 블라인드 평가표 (`results/test_blind_worksheet.md`, not included)

## 독립 평가

독립 평가자에게는 블라인드 평가표 (`results/test_blind_worksheet.md`, not included)와 표에 적힌 Test MP4 3개만 전달한다. 영상마다 두 응답의 순서를 무작위로 섞었다. 관리자는 기존 관찰 라벨·권장 확인 시각과 새 응답 ID의 대응을 `results/test_independent_private.json`에서 확인할 수 있다. 이 참고 파일과 기존 결과 폴더는 관리자만 사용한다. 현재 평가표는 미채점이다.

평가자가 표의 점수·근거 칸만 채운 사본을 받으면 프로젝트 폴더에서 다음 명령을 실행한다.

```text
python score.py --independent completed_worksheet.md --output independent_comparison.csv
```

출력 CSV에는 응답별 6개 항목과 모델별 항목 평균이 들어 있다. 차이는 `독립 평가 점수 − 기존 Codex 점수`다. NA는 차이와 평균에서 제외하고, 항목 평균에는 두 점수가 있는 응답만 포함한다. 집계에 포함된 응답 수는 `paired_count`에 남긴다. 출력 경로는 새 파일이어야 한다. 비교 CSV에도 모델 대응이 들어 있으므로 채점 제출 뒤에만 공개한다.

기존 라벨·채점표·응답 전문이 평가자에게 사전에 공개되면 평가 근거가 유출될 수 있다. 같은 영상 파일명을 통해 공개 결과와 대조하는 것도 가능하다. 이미 기존 자료를 본 평가자의 점수는 독립 블라인드 결과로 해석하기 어렵다. 응답을 원문 그대로 제공하므로, 모델명을 가리고 순서를 섞어도 단계 제목, 문체, 반복 양상으로 모델을 추정할 수 있다. 모델 노출이나 추정 여부는 평가표를 받은 뒤 별도로 기록한다.

접촉 표현을 확인할 때는 `python check_contact.py`를 실행한다. 한국어 텍스트 규칙에 걸린 근거 문구를 JSON으로 출력하며, 결과를 점수에 자동 반영하지 않는다.

평가 항목은 평가 기준 (`results/rubric.md`, not included)에 있다. Test 3개의 비교는 예비 실험이다. 같은 코트와 유사한 촬영 구도가 여러 분할에 나오며, 모델이 처음 보는 선수나 환경에 일반화하는지는 이 실험에서 검증하지 않는다. 접촉을 직접 볼 수 있는 정답 사례가 없으므로 명확한 접촉의 탐지 성능은 평가하지 않는다. 손실과 이 점수는 전문적인 코칭의 정확도를 입증하는 지표가 아니다.
