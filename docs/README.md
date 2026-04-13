# MCMT-PoC: Multi-Camera Multi-Target Tracking Proof of Concept

> TrackStudio 기반 멀티카메라 인물 추적 시스템 PoC  
> 목표: 2026년 5월 20일 세미나 발표

## 프로젝트 개요

Verkada ISC West 2026에서 시연된 멀티카메라 인물 추적 + 경로 시각화 시스템을 PoC로 구현한다.  
처음부터 만들지 않고, **TrackStudio**(Apache 2.0 오픈소스)를 기반으로 부족한 부분을 확장해 나간다.

### 왜 TrackStudio인가?

| 직접 구현 | TrackStudio 기반 |
|-----------|-----------------|
| Detection, Tracking, Streaming, Web UI 모두 구현 필요 | Detection(RF-DETR), Tracking(DeepSORT), Streaming(WebRTC), Web UI(React) 내장 |
| Cross-Camera 파이프라인 설계부터 시작 | BEV 클러스터링 기반 Cross-Camera Merging 이미 구현 |
| ReID 통합 직접 구현 | Torchreid 기반 ReID 이미 통합 |
| 예상 소요: 2-3개월 | 예상 소요: 5주 (5/20 세미나 목표 달성 가능) |

### TrackStudio에 없는 것 (= 우리가 추가할 것)

| 기능 | 필요 이유 | 추가 난이도 |
|------|----------|------------|
| Person Segmentation | 배경 제거로 ReID 정확도 +2~17% 향상 | 중 (YOLO-Seg 교체 or SAM2 추가) |
| 향상된 ReID | DeepSORT 내장 ReID는 성능 한계, 외부 SoTA 모델 필요 | 중 (FastReID/SigLIP2 통합) |
| Unified Timeline | Verkada 핵심 UX — 한 사람의 전체 이동 경로를 시간순 표시 | 상 (프론트엔드 개발) |
| 건물 평면도 오버레이 | BEV를 실제 도면 위에 표시 | 하 (이미지 오버레이) |
| 정량 평가 | 세미나에서 "좋다"를 숫자로 증명 | 중 (MOT/ReID 메트릭) |

## 문서 구조

| 문서 | 내용 |
|------|------|
| [01_roadmap.md](01_roadmap.md) | 5/20 세미나 데드라인 기반 주차별 실행 계획 |
| [02_architecture.md](02_architecture.md) | TrackStudio 아키텍처 분석 + 확장 설계 |
| [03_presentation_strategy.md](03_presentation_strategy.md) | 세미나 발표 전략 — 청중을 납득시키는 법 |
| [04_changelog.md](04_changelog.md) | 원본 TrackStudio 코드 수정 기록 |
| [05_setup_guide.md](05_setup_guide.md) | 환경 세팅, 설치, 실행 방법 상세 가이드 |
| [datasets.md](datasets.md) | 테스트용 공개 데이터셋 가이드 (MOT17, Market-1501, WILDTRACK, AI City) |

## 관련 프로젝트

| 경로 | 용도 |
|------|------|
| `reid/basic/` | 단일 카메라 파이프라인 학습 (Ultralytics 기반) |
| `reid/multi_camera_system/` | 기존 멀티카메라 조사 자료 |
| `reid/mcmt-poc/` | **이 프로젝트** — TrackStudio 기반 PoC |

## 핵심 레포지토리

- TrackStudio: https://github.com/playbox-dev/trackstudio (Apache 2.0)
- Playbox Trackers: https://github.com/playbox-dev/trackers
- Playbox deep-person-reid: https://github.com/playbox-dev/deep-person-reid
- Playbox keypoint ReID: https://github.com/playbox-dev/keypoint_promptable_reidentification (ECCV 2024)

---

*작성일: 2026-04-13*
