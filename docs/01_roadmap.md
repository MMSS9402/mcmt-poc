# 01. 실행 로드맵

> 오늘: 2026-04-13 (월) → 세미나: 2026-05-20 (수)  
> **남은 시간: 37일 (약 5.5주)**

## 진행 상황 요약

| 주차 | 기간 | 상태 | 주요 완료 사항 |
|------|------|------|---------------|
| Week 1 | 4/14-18 | 🔄 진행중 | 환경 셋업 ✅, 코드 분석 ✅, 확장지점 파악 ✅, 데모 실행 ⏳ |
| Week 2 | 4/21-25 | ⬜ 예정 | |
| Week 3 | 4/28-5/2 | ⬜ 예정 | |
| Week 4 | 5/5-9 | ⬜ 예정 | |
| Week 5 | 5/12-16 | ⬜ 예정 | |

> 최종 업데이트: 2026-04-14

## 타임라인 전체 요약

```
Week 1 (4/14-18)  ████████░░ TrackStudio 셋업 & 데모 & 코드 분석  ← 현재
Week 2 (4/21-25)  ░░░░░░░░░░ Segmentation 통합 + ReID 고도화
Week 3 (4/28-5/2) ░░░░░░░░░░ Cross-Camera 개선 + 정량 평가
Week 4 (5/5-9)    ░░░░░░░░░░ Verkada 스타일 UI + 통합 데모
Week 5 (5/12-16)  ░░░░░░░░░░ 발표 자료 완성 + 데모 시나리오 확정
5/19 (월)         ░░         리허설
5/20 (화→수)      ░          세미나 발표
```

---

## Week 1: TrackStudio 셋업 & 깊이 있는 코드 분석 (4/14 ~ 4/18)

### 목표
TrackStudio를 실제로 돌려보고, 코드를 완전히 이해하고, 확장 지점을 파악한다.

### Day 1-2: 환경 구축 & 데모 실행

| 작업 | 상세 | 완료 기준 |
|------|------|----------|
| 환경 설정 | Python 3.10+, Docker, uv 설치 | `trackstudio run` 명령 성공 |
| TrackStudio 클론 & 설치 | `git clone` → `pip install -e .` | import 성공 |
| MediaMTX 서버 | `docker compose up -d mediamtx` | RTSP 스트림 접속 확인 |
| 테스트 비디오 준비 | Kaggle Large Scale MC Dataset 다운로드 | `tests/videos/cam1.mp4`, `cam2.mp4` 배치 |
| 데모 실행 | `./test_mediamtx.sh` → `trackstudio run -c test_config.json` | 브라우저에서 BEV + Tracking 확인 |

### Day 3-5: 코드 분석 (확장을 위한 필수 작업)

소스 코드를 읽고 이해해야 할 핵심 파일:

| 우선순위 | 파일 | 왜 읽어야 하는가 | 크기 |
|---------|------|-----------------|------|
| 1 | `trackers/rfdetr.py` | Detection + Tracking 파이프라인 진입점. 새 tracker를 만들려면 이 구조를 알아야 함 | 14KB |
| 2 | `trackers/base.py` | `VisionTracker` 추상 클래스. `detect()`, `track()` 인터페이스 | 9KB |
| 3 | `mergers/bev_cluster.py` | Cross-Camera Merging의 핵심. BEV 좌표 변환 + 클러스터링 | 15KB |
| 4 | `mergers/base.py` | `BaseMerger` 추상 클래스 | 5KB |
| 5 | `models/reid_extractor.py` | Torchreid 기반 ReID feature 추출. 이걸 교체/확장할 것 | 8KB |
| 6 | `core/vision_api.py` | Vision 처리 전체 흐름. Detection→Tracking→Merge 파이프라인 | 30KB |
| 7 | `core/stream_combiner.py` | 스트림 + Vision 결과 합성. 시각화 오버레이 구현 | 39KB |
| 8 | `vision_config.py` | 설정 시스템. tracker/merger 등록 방법 | 16KB |
| 9 | `tracker_factory.py` | `@register_tracker_class` 플러그인 시스템 | 12KB |

**분석 문서**: 읽은 내용을 `docs/02_architecture.md`에 정리한다.

### Week 1 산출물
- [ ] TrackStudio 데모 동작 스크린샷/녹화 (발표 자료용) — ⏳ MediaMTX + 테스트 비디오 준비 필요
- [x] 코드 분석 문서 (`docs/02_architecture.md`) 완성 — ✅ 2026-04-14
- [x] 확장 포인트 목록 정리 — ✅ 6개 확장지점 식별 (`02_architecture.md` 참고)

### Week 1 추가 완료 사항
- [x] Conda 환경 생성 (Python 3.11) & TrackStudio 설치 — ✅
- [x] `rfdetr.py` 패치 (DeepSORT → ByteTrack 폴백) — ✅
- [x] DummyTracker / RFDETRTracker / BEVClusterMerger 초기화 검증 — ✅
- [x] 문서 정리: `04_changelog.md`, `05_setup_guide.md`, `datasets.md`, `README.md` — ✅
- [ ] 테스트 비디오 다운로드 (Kaggle Large Scale MC Dataset) — ⏳
- [ ] MediaMTX + RTSP 스트림 전체 데모 실행 — ⏳

---

## Week 2: Segmentation 통합 + ReID 고도화 (4/21 ~ 4/25)

### 목표
TrackStudio의 가장 큰 한계 두 가지를 해결한다: (1) Segmentation 없음 (2) ReID 성능 부족

### 2A: Person Segmentation 추가 (Day 1-3)

**전략**: TrackStudio의 플러그인 시스템을 활용해 새 Tracker를 만든다.

```python
@register_tracker_class("yoloseg")
class YOLOSegTracker(VisionTracker):
    """RF-DETR → YOLOv11-Seg로 교체하여 Detection + Segmentation + Tracking 통합"""
    
    def detect(self, frame, camera_id):
        # YOLO-Seg: detection + segmentation mask 동시 추출
        results = self.model.track(frame, persist=True, classes=[0])
        # results.boxes (bbox + track_id) + results.masks (segmentation)
        ...
    
    def track(self, detections, camera_id, timestamp, frame=None):
        # mask 정보를 track 결과에 포함
        ...
```

| 작업 | 상세 |
|------|------|
| YOLO-Seg Tracker 구현 | `@register_tracker_class("yoloseg")` — Detection + Seg + Tracking |
| Mask 데이터 전달 | Track 결과에 segmentation mask 포함하도록 데이터 구조 확장 |
| 시각화 | stream_combiner에서 mask 오버레이 렌더링 추가 |
| 비교 테스트 | RF-DETR(기존) vs YOLO-Seg(신규) 속도/정확도 비교 |

### 2B: ReID 모델 업그레이드 (Day 3-5)

**현재**: `models/reid_extractor.py` — Torchreid의 OSNet 사용  
**목표**: 배경 제거된 crop으로 ReID feature 추출 → 정확도 향상

| 작업 | 상세 |
|------|------|
| mask-based crop | segmentation mask로 배경을 제거한 person crop 생성 |
| FastReID SBS-S50 통합 | 더 강력한 ReID 모델로 교체 (또는 A/B 비교) |
| Feature 비교 실험 | bbox crop vs mask crop ReID 성능 비교 (Rank-1, mAP) |
| bev_cluster merger 수정 | ReID feature를 Cross-Camera Merging에 반영 강화 |

### Week 2 산출물
- [ ] YOLO-Seg 기반 새 Tracker 동작 확인 (mask 오버레이 시각화)
- [ ] mask-based ReID 성능 수치 (발표에서 "배경 제거로 X% 향상" 증명)
- [ ] 기존 TrackStudio 대비 개선 Before/After 비교 영상

---

## Week 3: Cross-Camera 매칭 개선 + 정량 평가 (4/28 ~ 5/2)

### 목표
Cross-Camera에서 같은 사람을 정확하게 매칭하고, 숫자로 증명할 수 있는 결과를 만든다.

### 3A: Cross-Camera 매칭 개선 (Day 1-3)

현재 TrackStudio의 `bev_cluster.py`는 **BEV 좌표 거리**로만 매칭한다.
이를 **Appearance(ReID) + Geometry(BEV)** 융합으로 개선한다.

| 작업 | 상세 |
|------|------|
| Affinity Fusion | BEV 거리 유사도 + ReID feature 코사인 유사도 가중 결합 |
| Global ID 할당 | 카메라 간 동일 인물에 일관된 Global ID 부여 |
| Re-identification 이벤트 | "Camera 1에서 사라진 사람이 Camera 2에서 다시 나타남" 감지 |
| 오탈 처리 | 잠시 가려졌다 다시 나타난 경우 ID 유지 |

### 3B: 정량 평가 — 발표의 핵심 (Day 3-5)

세미나에서 "좋다"를 주장하려면 **숫자**가 필요하다.

| 메트릭 | 의미 | 측정 방법 |
|--------|------|----------|
| MOTA (Multi-Object Tracking Accuracy) | 추적 정확도 | MOT17 GT 대비 평가 |
| IDF1 (ID F1 Score) | ID 일관성 — ID 스위치 적을수록 높음 | MOT17 GT 대비 평가 |
| Rank-1 / mAP | ReID 정확도 | Market-1501 평가 |
| Cross-Camera ID Accuracy | 카메라 간 동일인 매칭 정확도 | WILDTRACK 또는 자체 어노테이션 |
| FPS | 실시간성 | 처리 속도 측정 |

**핵심**: 아래 4가지 비교표를 만든다.

```
비교 1: TrackStudio 원본 vs 우리 버전 (MOTA, IDF1)
비교 2: bbox crop ReID vs mask crop ReID (Rank-1, mAP)
비교 3: BEV-only 매칭 vs BEV+ReID 매칭 (Cross-Camera ID Accuracy)
비교 4: 처리 속도 (FPS) — 실시간 가능 여부
```

### Week 3 산출물
- [ ] Cross-Camera 매칭 개선 전/후 비교 수치
- [ ] 4가지 비교표 (위 내용) — 발표 슬라이드에 직접 사용
- [ ] 2대 카메라 영상에서 동일인물 추적 데모 영상

---

## Week 4: Verkada 스타일 UI + 통합 데모 (5/5 ~ 5/9)

### 목표
발표에서 보여줄 수 있는 완성된 데모를 만든다.

### 4A: Unified Timeline (Day 1-3)

Verkada의 핵심 UX: 특정 인물을 클릭하면 그 사람이 각 카메라에서 포착된 시간순 타임라인을 보여준다.

| 작업 | 상세 |
|------|------|
| 백엔드 API | `/api/person/{global_id}/timeline` — 특정 인물의 전체 출현 기록 반환 |
| 데이터 모델 | `{global_id, camera_id, enter_time, exit_time, trajectory, thumbnail}` |
| 프론트엔드 | 시간축 기반 타임라인 UI 컴포넌트 (React) |
| 인물 검색 | 특정 사람 클릭 → 해당 인물의 전체 경로 하이라이트 |

### 4B: 건물 평면도 오버레이 (Day 3-4)

| 작업 | 상세 |
|------|------|
| 평면도 이미지 준비 | 테스트용 건물 평면도 이미지 (PNG) |
| BEV → 평면도 매핑 | BEV 좌표를 평면도 좌표로 변환 (Homography) |
| 프론트엔드 | BirdsEyeViewTab에 평면도 배경 이미지 오버레이 |
| 경로 시각화 | 인물별 이동 경로를 평면도 위에 선으로 표시 |

### 4C: 통합 테스트 (Day 5)

| 작업 | 상세 |
|------|------|
| 전체 파이프라인 | Camera → Detection+Seg → Tracking → Cross-Camera → Timeline |
| 엣지 케이스 | 사람 겹침, 가림, 유사한 옷차림 등 |
| 성능 프로파일링 | 병목 구간 확인 & 최적화 |
| 데모 시나리오 확정 | 발표에서 보여줄 데모 시나리오 2-3개 선정 |

### Week 4 산출물
- [ ] Unified Timeline 동작 데모
- [ ] 건물 평면도 위 경로 시각화
- [ ] 데모 시나리오 2-3개 확정 & 녹화

---

## Week 5: 발표 준비 (5/12 ~ 5/16)

### 목표
청중을 납득시킬 수 있는 발표 자료를 완성한다.

### Day 1-2: 슬라이드 작성

발표 구조 (20-25분 기준):

```
1. 문제 정의 (3분)
   — "건물에 카메라가 100대 있어도 특정 인물을 찾으려면 사람이 전부 봐야 한다"
   — Verkada가 이 문제를 어떻게 풀었는지 영상 시연

2. 기술 개요 (5분)
   — 전체 아키텍처: Detection → Segmentation → Tracking → Cross-Camera → Visualization
   — 각 모듈의 역할과 선택 이유

3. 왜 TrackStudio인가 (3분)
   — 직접 구현 vs 기존 오픈소스 활용 비교
   — "5주 만에 동작하는 PoC를 만들 수 있었던 이유"

4. 우리가 추가한 것 (5분)
   — Segmentation → ReID 정확도 향상 (수치 제시)
   — Cross-Camera 매칭 개선 (수치 제시)
   — Unified Timeline UI

5. 라이브 데모 (5분)
   — 시나리오 1: 2대 카메라에서 사람 추적
   — 시나리오 2: 특정 인물 클릭 → 타임라인 & 경로 표시
   — 시나리오 3: Before(TrackStudio 원본) vs After(우리 버전)

6. 향후 계획 (2분)
   — 카메라 수 확장, 실시간 최적화, 실제 환경 테스트

7. Q&A (5분)
```

### Day 3: 데모 안정화

| 작업 | 상세 |
|------|------|
| 데모 환경 고정 | 발표용 노트북/서버에서 동작 확인 |
| 폴백 계획 | 라이브 데모 실패 시 녹화 영상 준비 |
| 네트워크 독립 | 오프라인에서도 동작하도록 로컬 비디오 준비 |

### Day 4-5: 리허설 & 보완

| 작업 | 상세 |
|------|------|
| 혼자 리허설 | 시간 배분 확인, 어색한 전환 수정 |
| 동료 리뷰 | 1-2명에게 미리 발표해보고 피드백 |
| Q&A 대비 | 예상 질문 목록 & 답변 준비 |

### 5/19 (월): 최종 리허설
### 5/20 (수): 세미나 발표

### Week 5 산출물
- [ ] 발표 슬라이드 최종본
- [ ] 녹화 데모 영상 (폴백용)
- [ ] Q&A 예상 질문 & 답변 목록

---

## 리스크 관리

| 리스크 | 영향 | 확률 | 완화 방법 |
|--------|------|------|----------|
| TrackStudio 설치 실패 | Week 1 지연 | 중 | Docker 기반 환경으로 격리, Issue 참고 |
| Segmentation 추가 시 FPS 저하 | 실시간성 상실 | 상 | YOLO-Seg (가벼움) 우선 사용, SAM2는 후순위 |
| Cross-Camera 매칭 정확도 부족 | 발표 데모 설득력 저하 | 중 | 통제된 환경(2대 카메라, 소수 인원)으로 데모 |
| UI 개발 시간 부족 | Unified Timeline 미완성 | 상 | 핵심 기능만 먼저 (타임라인 표시), 디자인은 최소화 |
| 발표 시 라이브 데모 실패 | 신뢰도 하락 | 중 | 녹화 영상 반드시 준비 (Week 4에서) |

## 우선순위 기준: "발표에서 빠지면 안 되는 것"

세미나에서 반드시 보여줘야 하는 것 (Must-have):

1. **멀티카메라 실시간 추적 데모** — 2대 이상 카메라에서 동시에 사람을 추적
2. **Cross-Camera ID 매칭** — 카메라 1에서 사라진 사람이 카메라 2에서 같은 ID로 나타남
3. **정량 비교 수치** — "TrackStudio 원본 대비 X% 개선"
4. **왜 이 접근법인지 논리** — 직접 구현 vs 오픈소스 활용, Segmentation의 효과

있으면 좋지만 빠져도 되는 것 (Nice-to-have):

5. Unified Timeline UI
6. 건물 평면도 오버레이
7. 3대 이상 카메라 데모

→ **시간이 부족하면 Week 4의 UI 작업을 축소하고, Week 3까지의 결과로 발표한다.**

---

*작성일: 2026-04-13*  
*최종 수정: 2026-04-14 — Week 1 진행 상황 반영*  
*다음 업데이트: Week 1 완료 후 (4/18)*
