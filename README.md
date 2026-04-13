# MCMT-PoC: Multi-Camera Multi-Target Tracking

> TrackStudio 기반 멀티카메라 인물 추적 시스템 PoC  
> 목표: 2026-05-20 세미나 발표

## 빠른 시작

```bash
# 1. 환경 생성 & 활성화
conda create -n trackstudio python=3.11 -y
conda activate trackstudio

# 2. TrackStudio 설치
cd mcmt-poc/trackstudio
pip install -e .

# 3. 동작 확인
python -c "import trackstudio as ts; print(ts.__version__, ts.list_trackers())"
```

자세한 설명은 아래 또는 [docs/05_setup_guide.md](docs/05_setup_guide.md) 참고.

---

## 프로젝트 구조

```
mcmt-poc/
├── README.md                 ← 이 파일
├── trackstudio/              ← TrackStudio 원본 (git clone + 패치)
│   ├── trackstudio/          ← Python 패키지 소스
│   │   ├── trackers/         ← Detection & Tracking (rfdetr, dummy)
│   │   ├── mergers/          ← Cross-Camera Merging (bev_cluster)
│   │   ├── models/           ← ReID feature extraction (TorchReID)
│   │   ├── core/             ← Pipeline orchestration, WebRTC, API
│   │   └── calibration/      ← Camera calibration (Homography)
│   ├── web/                  ← React 프론트엔드 소스
│   ├── custom_tracker_examples/
│   ├── tests/
│   ├── compose.yaml          ← MediaMTX Docker 설정
│   └── test_config.json      ← 테스트 실행 설정
└── docs/
    ├── README.md             ← 문서 색인
    ├── 01_roadmap.md         ← 5주 실행 로드맵
    ├── 02_architecture.md    ← TrackStudio 코드 분석 & 확장 지점
    ├── 03_presentation_strategy.md
    ├── 04_changelog.md       ← 원본 코드 수정 기록
    ├── 05_setup_guide.md     ← 환경 세팅 상세 가이드
    └── datasets.md           ← 공개 데이터셋 가이드
```

## 문서 안내

| 문서 | 내용 |
|------|------|
| **[docs/05_setup_guide.md](docs/05_setup_guide.md)** | 환경 세팅, 설치, 실행 방법 상세 가이드 |
| **[docs/04_changelog.md](docs/04_changelog.md)** | 원본 TrackStudio에서 수정한 내용 기록 |
| [docs/datasets.md](docs/datasets.md) | 테스트용 공개 데이터셋 (MOT17, Market-1501, WILDTRACK, AI City) |
| [docs/01_roadmap.md](docs/01_roadmap.md) | 5/20 세미나 기준 주차별 실행 계획 |
| [docs/02_architecture.md](docs/02_architecture.md) | TrackStudio 아키텍처 분석 + 6개 확장 지점 |
| [docs/03_presentation_strategy.md](docs/03_presentation_strategy.md) | 세미나 발표 전략 |

## 원본 코드 수정 요약

TrackStudio 원본에서 아래 사항을 수정했다. 상세 내용은 [docs/04_changelog.md](docs/04_changelog.md) 참고.

| 파일 | 수정 내용 | 이유 |
|------|----------|------|
| `trackers/rfdetr.py` | `DeepSORTTracker` → `ByteTrackTracker` 폴백 | `trackers>=2.x`에서 DeepSORT 제거됨 |

## Git에서 제외된 파일 & 재현 방법

Git에 올리기엔 너무 큰 파일들은 `.gitignore`로 제외되어 있다. 클론 후 아래 절차로 복원할 수 있다.

### 모델 파일 (자동 다운로드)

아래 모델들은 **첫 실행 시 자동으로 다운로드**되므로 별도 작업이 필요 없다.

| 파일 | 크기 | 용도 | 다운로드 시점 |
|------|------|------|-------------|
| `rf-detr-base.pth` | 356MB | RF-DETR Object Detection 모델 | `RFDETRTracker` 첫 초기화 시 (`rfdetr` 패키지가 자동 다운로드) |
| `osnet_x1_0_*.pth` | ~11MB | TorchReID Person ReID 모델 (OSNet) | `TorchReIDExtractor` 첫 초기화 시 (`torchreid`가 자동 다운로드) |

```bash
# 모델 다운로드를 미리 해두고 싶다면:
conda activate trackstudio
python -c "
from rfdetr.detr import RFDETRBase
model = RFDETRBase(resolution=560)  # rf-detr-base.pth 자동 다운로드
print('RF-DETR 모델 준비 완료')
"
```

### 테스트 비디오

| 제외 경로 | 용도 | 다운로드 방법 |
|----------|------|-------------|
| `trackstudio/tests/videos/cam1.mp4` | 카메라 0 테스트 스트림 | 아래 Kaggle 데이터셋에서 다운로드 |
| `trackstudio/tests/videos/cam2.mp4` | 카메라 1 테스트 스트림 | 아래 Kaggle 데이터셋에서 다운로드 |

```bash
# Kaggle Large Scale Multi-Camera Detection Dataset
# https://www.kaggle.com/datasets/aryashah2k/large-scale-multicamera-detection-dataset

mkdir -p trackstudio/tests/videos
# Kaggle에서 다운로드 후 비디오 2개를 배치:
cp <다운로드경로>/video1.mp4 trackstudio/tests/videos/cam1.mp4
cp <다운로드경로>/video2.mp4 trackstudio/tests/videos/cam2.mp4
```

> 비디오 없이도 FFmpeg 테스트 패턴으로 스트리밍 동작은 확인 가능. 자세한 내용은 [docs/05_setup_guide.md](docs/05_setup_guide.md) 참고.

### .gitignore 정책 요약

| 패턴 | 이유 |
|------|------|
| `*.pth`, `*.pt`, `*.onnx`, `*.engine`, `*.weights`, `*.h5`, `*.bin` | 대용량 모델 파일 |
| `trackstudio/tests/videos/` | 테스트 비디오 (수백 MB) |
| `data/` | 평가용 데이터셋 (수 GB) |
| `trackstudio/trackstudio.egg-info/` | 빌드 아티팩트 |
| `trackstudio/uv.lock` | uv 패키지 매니저 락 파일 |

## 핵심 레포지토리

- **TrackStudio**: https://github.com/playbox-dev/trackstudio (Apache 2.0)
- **RF-DETR**: https://github.com/roboflow/rf-detr
- **Roboflow Trackers**: https://github.com/roboflow/trackers
- **TorchReID**: https://github.com/KaiyangZhou/deep-person-reid

---

*작성일: 2026-04-14*
