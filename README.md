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

## 핵심 레포지토리

- **TrackStudio**: https://github.com/playbox-dev/trackstudio (Apache 2.0)
- **RF-DETR**: https://github.com/roboflow/rf-detr
- **Roboflow Trackers**: https://github.com/roboflow/trackers
- **TorchReID**: https://github.com/KaiyangZhou/deep-person-reid

---

*작성일: 2026-04-14*
