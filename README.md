# Multi-Task U-Net for Liver Fibrosis Staging and Segmentation

간 조직 영상에서 **섬유화 단계 분류(F0~F4)**와 **영역 분할**을 하나의 네트워크로 동시에 학습하는 멀티태스크 학습 연구입니다. (석사 과정, IIPLab)

## 배경

- 섬유화 단계 판정과 병변 영역 분할은 보통 별도 모델로 다룬다.
- 두 작업은 같은 조직 특징을 공유하므로, 인코더를 공유해 함께 학습하면 적은 데이터에서도 서로의 학습을 돕는다(공유 표현, 정규화 효과)는 가설을 검증했다.

## 방법

```
입력 영상 ──▶ 공유 인코더 ──┬──▶ 디코더 ──▶ 분할 마스크
                             └──▶ 분류 헤드 ──▶ 섬유화 단계 (F0~F4)
```

- **백본 비교**: U-Net, U-Net++, U-Net 3+ (Deep Supervision, CGM 포함), 그리고 각각의 멀티스케일 변형(msUNet)
- **손실 함수**: `L = λ · L_cls + (1 − λ) · L_seg` (기본 λ = 0.3)
  - 분류: Cross-Entropy
  - 분할: BCE / Cross-Entropy, 그리고 U-Net 3+ 하이브리드 손실 실험을 위한 Dice, Focal, MS-SSIM 손실 구현
- **학습**: RMSprop, Cosine 학습률 스케줄, TensorBoard 로깅
- **비교 실험(Ablation)**: 분할만 학습(`train_only_*`) vs 멀티태스크 학습(`train_*`)

## 결과

| 모델 | 학습 방식 | 분류 정확도 | Dice |
|---|---|---|---|
| U-Net | 분할 단독 | – | `TODO` |
| U-Net | 멀티태스크 | `TODO` | `TODO` |
| U-Net 3+ | 분할 단독 | – | `TODO` |
| U-Net 3+ | 멀티태스크 | `TODO` | `TODO` |
| msUNet 3+ | 멀티태스크 | `TODO` | `TODO` |

## 코드 구성

| 파일 | 역할 |
|---|---|
| `dataset.py` | 단계별 폴더 구조에서 영상, 마스크, 분류 라벨을 함께 로드 |
| `data_setting.py` | 원본 데이터 정리 및 train/test 분할 |
| `train_UNet.py`, `train_UNet+++.py`, `train_msUNet.py`, `train_msUNet+++.py` | 멀티태스크 학습 |
| `train_only_UNet.py`, `train_only_UNet+++.py` | 분할 단독 학습 (비교군) |
| `bceLoss.py`, `diceLoss.py`, `focalLoss.py`, `msssimLoss.py` | 손실 함수 구현 |
| `eval.py` | 분류 정확도와 Dice 계수 평가 |
| `predict.py`, `test_seg.py`, `data_vis.py` | 추론과 결과 시각화 |

## 참고

- 의료 데이터는 기관 보안 정책에 따라 포함하지 않습니다.
- 네트워크 정의(`unet/`)와 유틸리티(`utils/`)는 이 저장소에 포함되어 있지 않습니다. `TODO: 추가 예정 또는 원본 구현 링크`

## 기술 스택

Python, PyTorch, TensorBoard, NumPy, Pillow
