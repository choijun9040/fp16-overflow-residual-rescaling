# 비전-언어 모델과 확산 모델의 축소 배포를 위한 오버플로 진단 및 잔차 재조정

*Overflow Diagnosis and Residual Rescaling for Low-Precision Deployment of Vision-Language and Diffusion Models*

석사학위논문 연구의 코드와 측정 결과이다.

## 문제

fp16의 표현 상한은 65,504이다. 연산 결과 하나라도 상한을 초과하면 ±무한대가 되고, 이어지는 연산에서 NaN으로 번져 그 입력의 출력 전체가 무효가 된다(**출력 상실**). bf16은 범위가 넓지만, bf16을 지원하지 않는 가속기(예: Jetson DLA)가 있고 가수가 7비트여서 fp16(10비트)보다 덜 정밀하다.

무교정 fp16에서 측정한 상실:

| 대상 | 상실 |
|---|---|
| Qwen2.5-VL-3B 비전 인코더 (DriveLM 검증 799장) | 571/799 (71.5%) |
| Gemma 4 비전 인코더 (승격 없는 fp16) | 799/799 |
| SDXL VAE 디코더 (운전 장면 프롬프트 생성 잠재) | 149/149 |
| FLUX.1-schnell 트랜스포머 (클리핑 해제) | 149/149 |

## 방법

1. **표현 범위 여유 진단**: 오버플로가 일어나지 않는 bf16으로 진단 집합(평가와 겹치지 않는 입력 100개)을 한 번 순전파하며 모든 연산 출력의 최대 절댓값을 측정하여, 오버플로 지점과 최댓값 M을 식별한다.
2. **잔차 재조정(residual rescaling, RR)**: 잔차 흐름에 값을 기록하는 층의 가중치·편향을 c배, 잔차 흐름을 입력받는 정규화의 eps를 c²배, 정규화가 아닌 출력부의 가중치를 1/c배 한다. 입력을 c배 하고 eps를 c²배 하면 정규화 출력이 변하지 않으므로 fp32 함수는 유지되고 잔차 흐름의 크기만 c배가 된다. c = min(1, 2^⌊log₂(32,752 ÷ M)⌋)이며, 학습이 필요하지 않다.
3. **자동 구성 도구**: 진단이 식별한 목표 초과 연산에서 연산 그래프를 따라 c배 하여도 fp32 함수가 유지되는 텐서 영역을 확장하고, 영역 경계의 층(기록 층·입력 정규화·출력부)을 식별하여 교정을 구성한다.

## 주요 결과

모든 대상의 평가 입력에서 교정 후 fp16 출력 상실이 관측되지 않았다. 오차와 일치율은 원본 모델의 fp32 출력을 기준으로 한다.

| 대상 | 비교 | 잔차 재조정 |
|---|---|---|
| SDXL VAE 디코더, 생성 잠재 PSNR 중앙값 | SDXL-VAE-FP16-Fix 47.4 dB | **67.8 dB** |
| SDXL VAE, COCO val2017 재구성 PSNR (인코더·디코더 fp16) | FP16-Fix 38.2 dB | **45.1 dB** |
| FLUX.1-schnell 최종 잠재 상대 오차 중앙값 | Draw Things 공개 설정 0.3226, bf16 0.1533 | **0.0763** |
| Qwen2.5-VL-3B 비전 인코더 상대 오차 중앙값 | bf16 0.1835 | **0.0558** |
| Gemma 4 비전 인코더 상대 오차 중앙값 | bf16 0.1189~0.1308 | **0.0380~0.0433** |
| Qwen fp32 생성과 답이 일치하는 문항 비율 | bf16 40.9% | **73.1%** |
| TensorRT fp16 엔진 상실 (A100 / Jetson Orin Nano) | 무교정 68.8% / 69.5% | **0 / 0** |

**한계**: 정규화 뒤 블록 내부(MLP 중간 활성, 어텐션 점수)에서 오버플로가 일어나는 모델은 교정할 수 없다. 배포 입력의 활성이 최댓값 M에 여유 배수(2.27~3.79배)를 곱한 값을 초과하면 오버플로가 일어날 수 있다. 배포 런타임 검증은 Qwen 비전 인코더 하나와 한 처리 해상도(1596×896)에서만 수행하였다.

## 디렉터리

```
scripts/        측정·교정·비교 스크립트
  orin/         Jetson Orin Nano 실행 스크립트
eval_results/
  cmp/          SDXL VAE·FLUX.1-schnell·공식 VLM·TensorRT 비교 결과 (JSON/JSONL, 정성 예시 이미지)
  fixfam/       공식 VLM 잔차 재조정 구성과 결과
  orin_dlm/     Jetson Orin Nano TensorRT 결과
```

## 주요 스크립트

| 단계 | 스크립트 |
|---|---|
| 자동 구성 도구 | `auto_resid.py`, 시험 `test_auto_resid_vae.py`·`test_auto_resid_flux.py`·`test_auto_resid_towers.py` |
| 진단 | `qwen_block_profile.py`, `headroom_ext.py`, `cmp_sdxl_classify.py`, `probe_gemma4_vision.py` |
| c 결정 (진단 집합) | `calib_train100.py`, `cmp_sdxl_calib.py`, `cmp_sdxl_calib_coco.py` |
| SDXL VAE | `cmp_sdxl_gen.py`(생성 잠재), `cmp_sdxl_coco.py`(COCO 재구성), `sdxl_encoder_resid.py`, `sdxl_coco_equiv.py`, `sdxl_gen_bf16.py` |
| FLUX.1-schnell | `flux_embed.py`, `cmp_flux.py`, `flux_rev35.py`, `flux_qual.py` |
| 공식 VLM | `make_official_resid_state.py`, `gemma_fp16_error.py`, `probe_gemma4_e2e.py` |
| 배포 | `export_vision_tower_onnx.py`, `onnx_verify799.py`, `cmp_trt_eval.py`, `rev28_rebuild.py`, `make_orin_pkg_dlm.sh`, `orin/orin_run_dlm.sh` (`ORIN_DLM_README.md`) |
| 민감도 | `diag_sensitivity.py`, `sens_sdxl.py`, `sens_flux.py`, `sens_coco.py` |
| 프롬프트·목록 | `rev44_prompts.py`, `make_drivelm_official_lists.py`, `make_image_paths.py`, `scene_map.py` |

스크립트 주석과 로그 메시지는 한국어로 작성되어 있다. 각 파일 첫 줄에 용도와 작성일을 적었다.

## 데이터

- DriveLM-nuScenes 검증 분할(149개 장면, 전방 카메라 키프레임 799장), 진단 집합은 학습 분할에서 추출
- 확산 모델 프롬프트: nuScenes 장면 설명에 고정 접두어 「A dashcam photo of a driving scene: {설명}」
- COCO val2017 5,000장(256×256 영역을 무작위 위치에서 잘라 냄, FP16-Fix 원문 조건)

데이터셋과 모델 가중치는 포함하지 않는다. 각 배포처의 약관에 따라 내려받아야 한다.

## 실행 환경

실행 환경은 `INSTALL.md`에 있다. 스크립트는 원격 A100 서버에서 실행하였으므로 데이터·체크포인트 경로(`/workspace/…` 등)가 코드에 포함되어 있다. 다른 환경에서는 경로를 변경해야 한다.
