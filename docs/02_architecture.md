# 02. TrackStudio 아키텍처 분석

> 분석일: 2026-04-14  
> 대상: [playbox-dev/trackstudio](https://github.com/playbox-dev/trackstudio) v0.1.0  
> 라이선스: Apache 2.0

---

## 1. 전체 아키텍처 개요

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TrackStudio System                          │
│                                                                     │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │ RTSP/RTMP│───▶│StreamCombiner│───▶│  VisionAPI   │              │
│  │ Cameras  │    │  (OpenCV)    │    │ (Orchestrator)│              │
│  └──────────┘    └──────┬───────┘    └──────┬───────┘              │
│                         │                    │                      │
│                         ▼                    ▼                      │
│                  ┌──────────────┐    ┌──────────────┐              │
│                  │   WebRTC     │    │  Processing  │              │
│                  │  (aiortc)    │    │  Pipeline    │              │
│                  └──────┬───────┘    └──────┬───────┘              │
│                         │                    │                      │
│                         ▼            ┌───────┴────────┐            │
│                  ┌──────────────┐    │                │            │
│                  │  Browser UI  │    ▼                ▼            │
│                  │  (React+TS)  │  Tracker         Merger          │
│                  └──────────────┘  (per-cam)    (cross-cam)        │
│                                      │                │            │
│                              ┌───────┴───────┐        │            │
│                              ▼       ▼       ▼        ▼            │
│                           Detect   Track   BEV    BEV Cluster      │
│                            │        │      Transform  + ReID       │
│                            ▼        ▼                              │
│                         RF-DETR  DeepSORT                          │
│                                  + TorchReID                       │
└─────────────────────────────────────────────────────────────────────┘
```

### 데이터 흐름 (6단계 파이프라인)

```
Step 1: Layout Calc     — 그리드 배치 계산 (1/2/4 카메라)
Step 2: Frame Extract   — Combined frame에서 개별 카메라 프레임 추출 (720x480)
Step 3: Detect + Track  — 카메라별 Detection(RF-DETR) → Tracking(DeepSORT)
Step 4: BEV Transform   — 카메라 좌표 → BEV 좌표 변환 (Homography)
Step 5: ReID Features   — 카메라별 Track에서 appearance feature 추출 (TorchReID)
Step 6: Cross-Cam Merge — BEV 공간 거리 + ReID 유사도로 Global ID 할당
```

---

## 2. 핵심 모듈 상세 분석

### 2.1 Tracker 시스템

#### `trackers/base.py` — 추상 인터페이스

| 클래스 | 역할 |
|--------|------|
| `Detection` | 단일 프레임 감지 결과 (bbox, confidence, class) |
| `Track` | 단일 카메라 내 추적 결과 (track_id, bbox, camera_id) |
| `BEVTrack` | BEV 좌표계 추적 결과 (bev_x, bev_y, global_id, trajectory) |
| `VisionResult` | 전체 프레임 처리 결과 (all_stream_detections, all_stream_tracks, bev_tracks) |
| `VisionTracker` | **추상 베이스 클래스** — 모든 tracker가 구현해야 할 인터페이스 |

**`VisionTracker` 필수 메서드:**

```python
class VisionTracker(ABC):
    def detect(self, frame, camera_id) -> list[Detection]           # 필수
    def track(self, detections, camera_id, timestamp, frame) -> list[Track]  # 필수
    def transform_to_bev(self, tracks) -> list[BEVTrack]            # 필수
    def get_config_schema(self) -> dict                              # 필수
    def update_config(self, config_update) -> None                   # 필수
    def get_statistics(self) -> dict                                 # 필수
    def get_reid_features(self, frame, tracks) -> np.ndarray | None  # 선택 (기본: None 반환)
```

#### `trackers/rfdetr.py` — 실제 구현

- **Detection**: RF-DETR (Real-Time DEtection TRansformer) — person class(id=1)만 필터링
- **Tracking**: DeepSORT (`trackers` 패키지) — ReID feature 기반 association
- **ReID**: TorchReID의 OSNet (`osnet_x1_0`) — bbox crop → L2 정규화된 512차원 벡터
- **BEV 변환**: bbox 하단 중앙(발 위치) → Homography 적용

**핵심 동작:**
1. `model.predict(frame)` → supervision.Detections
2. confidence/크기/aspect ratio 필터링
3. DeepSORT `tracker.update(sv_detections, frame)` → tracker_id 할당
4. `calibration.transform_points_to_bev()` → BEV 좌표

### 2.2 Merger 시스템

#### `mergers/base.py` — 추상 인터페이스

```python
class VisionMerger(ABC):
    def merge(self, bev_tracks, timestamp, stream_frames, reid_features) -> list[BEVTrack]  # 필수
    def get_statistics(self) -> dict                                                         # 필수
    def reset(self) -> None                                                                  # 선택
    def get_config_schema(self) -> dict                                                      # 선택
    def update_config(self, config_update) -> None                                           # 선택
```

#### `mergers/bev_cluster.py` — 실제 구현 (BEV Cluster Merger)

**알고리즘:**

1. **TrackCandidate 생성**: 각 BEV track을 (camera_id, position, appearance_features)로 래핑
2. **인접 행렬 구성**: 모든 track 쌍에 대해
   - 같은 카메라면 → 매칭 제외 (핵심!)
   - `spatial_dist > spatial_threshold(50px)` → 제외
   - ReID feature 있으면: `cosine_distance > appearance_threshold(0.4)` → 제외
   - 두 조건 모두 통과 → 연결
3. **Connected Components (DFS)**: 인접 행렬에서 클러스터 추출
4. **Global ID 할당**:
   - 단일 track → 기존 mapping 확인 or 새 ID
   - 멀티카메라 클러스터 → 기존 global track 병합 or 새 global track 생성
5. **Track 정리**: `max_track_age_s(3초)` 초과 시 삭제

**핵심 한계점:**
- BEV 공간 거리(`spatial_threshold`)에 크게 의존
- ReID feature가 있어도 보조적 역할 (거리 필터 통과 후에만 검사)
- appearance feature 평균이 단순 산술평균 (가중 평균 아님)
- 클러스터링이 greedy — 최적 매칭 보장 안 됨

### 2.3 ReID 시스템

#### `models/reid_extractor.py` — TorchReIDExtractor

- **모델**: TorchReID의 `osnet_x0_25` (기본) 또는 `osnet_x1_0`
- **입력**: BGR 프레임 + bounding boxes (x1,y1,x2,y2)
- **처리**:
  1. bbox로 crop 추출
  2. TorchReID FeatureExtractor에 crop 리스트 전달
  3. L2 정규화
- **출력**: (N, 512) 특징 벡터

**DeepSORT 호환**: `__call__` 메서드로 supervision.Detections도 직접 처리 가능

#### `models/reid_singleton.py` — 싱글톤 패턴
- GPU 메모리 절약: tracker와 merger가 같은 ReID 인스턴스 공유
- `vision_factory.py`의 `_optimize_shared_resources()`에서 추가 최적화

### 2.4 파이프라인 오케스트레이터

#### `core/vision_api.py` — VisionAPI

- **Vision FPS 제어**: UI(30fps)와 독립적으로 vision은 10fps로 처리
- **캐싱**: 처리하지 않는 프레임은 이전 결과 재사용
- **6단계 파이프라인**: 각 단계별 타이밍 측정
- **Calibration 위임**: tracker의 calibration 모듈에 위임

#### `core/stream_combiner.py` — StreamCombinerTrack

- OpenCV `VideoCapture`로 RTSP/RTMP 스트림 캡처
- 그리드 레이아웃으로 합성 (1~4 카메라)
- aiortc `VideoStreamTrack` 상속 → WebRTC 전송
- 시간 지연(time-shift) 기능: 스트림별 독립 지연
- 비동기 vision 처리: `asyncio.create_task`로 비차단

### 2.5 플러그인 시스템

#### 이중 레지스트리 아키텍처

**1. Tracker/Merger Registry** (`trackers/__init__.py`, `mergers/__init__.py`)
```python
tracker_registry = TrackerRegistry()    # 클래스 레지스트리
merger_registry = MergerRegistry()      # 클래스 레지스트리
```

**2. Config Registry** (`config_registry.py`)
```python
@register_tracker_config("name")    # 설정 클래스 등록 → UI 자동 생성
@register_merger_config("name")     # 설정 클래스 등록 → UI 자동 생성
```

**3. Factory에서의 등록** (`tracker_factory.py`)
```python
@register_tracker_class("name")     # 추적기 클래스 등록
TRACKER_REGISTRY: dict              # 런타임 레지스트리
```

**새 Tracker 추가 절차:**
1. `BaseTrackerConfig`을 상속한 Config 클래스 → `@register_tracker_config("name")`
2. `VisionTracker`를 상속한 Tracker 클래스 → `@register_tracker_class("name")`
3. 끝! — VisionSystemConfig가 동적으로 갱신되어 UI에 자동 반영

---

## 3. 의존성 분석

| 패키지 | 역할 | 버전 |
|--------|------|------|
| `rfdetr` | Object Detection (RF-DETR) | git+github |
| `trackers` | DeepSORT tracking | latest |
| `torchreid` | ReID feature extraction (OSNet) | latest |
| `supervision` | Detection 데이터 구조 | latest |
| `torch` / `torchvision` | 딥러닝 프레임워크 | ≥2.0 |
| `opencv-python` | 영상 처리, 스트림 캡처 | ≥4.8 |
| `fastapi` / `uvicorn` | 웹 서버 | ≥0.104 |
| `aiortc` | WebRTC 스트리밍 | ≥1.6 |
| `pydantic` | 설정 시스템 | ≥2.5 |
| `click` / `rich` | CLI | latest |

---

## 4. 확장 지점 (Extension Points) — 우리가 수정할 곳

### EP1: 새로운 Tracker 추가 (YOLO-Seg)
**목표**: RF-DETR → YOLOv11-Seg로 교체하여 Detection + Segmentation + Tracking 통합

**수정 파일**: 새 파일 생성만으로 가능 (플러그인 시스템 활용)

```python
# trackstudio/trackers/yoloseg.py (새로 생성)
@register_tracker_config("yoloseg")
class YOLOSegTrackerConfig(BaseTrackerConfig):
    model_size: str = "yolo11n-seg"   # nano/small/medium
    confidence: float = 0.25
    ...

@register_tracker_class("yoloseg")
class YOLOSegTracker(VisionTracker):
    def detect(self, frame, camera_id) -> list[Detection]:
        # YOLO-Seg 추론 → Detection + Segmentation Mask 동시 추출
        results = self.model.track(frame, persist=True, classes=[0])
        ...

    def track(self, detections, camera_id, timestamp, frame) -> list[Track]:
        # YOLO 내장 tracker 사용 (BoT-SORT) 또는 별도 DeepSORT
        ...

    def get_reid_features(self, frame, tracks) -> np.ndarray:
        # ★ 핵심 확장: mask 기반 crop → ReID feature 추출
        for track in tracks:
            mask = track.mask  # segmentation mask
            masked_crop = frame * mask  # 배경 제거
            feature = reid_extractor(masked_crop)
        ...
```

**영향 범위**: 
- `trackers/__init__.py`에 import 추가 필요
- `Detection` dataclass에 `mask` 필드 추가 가능 (optional)
- `Track` dataclass에 `mask` 필드 추가 가능 (optional)

### EP2: ReID 모델 업그레이드
**목표**: OSNet → FastReID SBS-S50 또는 더 강력한 모델

**수정 파일**: `models/reid_extractor.py`

```python
# 방법 1: 기존 TorchReIDExtractor 확장
class FastReIDExtractor(TorchReIDExtractor):
    def __init__(self, model_name="sbs_S50"):
        # FastReID 모델 로드
        ...

# 방법 2: mask-based crop 지원 추가
class MaskReIDExtractor(TorchReIDExtractor):
    def extract_features(self, frame, detections, masks=None):
        if masks is not None:
            # 배경 제거된 crop 사용
            crops = [frame * mask for mask in masks]
        else:
            # 기존 bbox crop
            crops = [frame[y1:y2, x1:x2] for ...]
        ...
```

**영향 범위**:
- `reid_singleton.py` 수정 (새 모델 타입 지원)
- `rfdetr.py`의 `_initialize_reid()` 수정

### EP3: Cross-Camera Merger 개선
**목표**: BEV 거리 + ReID 유사도 가중 결합 → 더 정확한 매칭

**수정 파일**: `mergers/bev_cluster.py`

```python
# 현재: spatial_dist 필터 → appearance_dist 필터 (순차적)
# 개선: weighted fusion

def _compute_affinity(self, candidate_i, candidate_j):
    spatial_dist = np.linalg.norm(...)
    spatial_score = 1.0 - min(spatial_dist / self.config.spatial_threshold, 1.0)

    if feat_i is not None and feat_j is not None:
        cosine_sim = np.dot(feat_i, feat_j) / (...)
        appearance_score = cosine_sim
    else:
        appearance_score = 0.5  # neutral

    # Weighted fusion
    w = self.config.appearance_weight  # 기존 필드 활용!
    combined_score = (1 - w) * spatial_score + w * appearance_score
    return combined_score
```

**또는 새 Merger 생성:**
```python
@register_merger_config("affinity_fusion")
class AffinityFusionConfig(BaseModel):
    ...

class AffinityFusionMerger(VisionMerger):
    def merge(self, bev_tracks, timestamp, stream_frames, reid_features):
        # Hungarian algorithm으로 최적 매칭
        ...
```

### EP4: Data Model 확장 (Segmentation Mask)
**목표**: `Detection`/`Track`에 segmentation mask 정보 추가

**수정 파일**: `trackers/base.py`

```python
@dataclass
class Detection:
    bbox: tuple[int, int, int, int]
    confidence: float
    class_name: str
    class_id: int
    mask: np.ndarray | None = None      # ★ 새 필드

@dataclass
class Track:
    track_id: str
    bbox: tuple[int, int, int, int]
    confidence: float
    age: int
    camera_id: int
    mask: np.ndarray | None = None      # ★ 새 필드
```

**영향 범위**: Optional 필드이므로 기존 코드 호환성 유지

### EP5: Visualization (Mask Overlay)
**목표**: `stream_combiner.py`에서 segmentation mask 오버레이 렌더링

**수정 위치**: `core/stream_combiner.py`의 `_process_frame_vision()` 또는 별도 시각화 모듈

### EP6: Unified Timeline API
**목표**: `/api/person/{global_id}/timeline` 엔드포인트

**수정 위치**: `core/api/` 디렉토리에 새 모듈 추가
- `BEVClusterMerger.global_tracks` 데이터 활용
- GlobalTrack의 `positions`, `camera_tracks` 필드가 이미 타임라인 데이터

---

## 5. 주요 설계 패턴

### 패턴 1: Plugin Architecture (Decorator-based)
```
@register_tracker_config("name")  →  config_registry에 설정 등록
@register_tracker_class("name")   →  tracker_factory에 클래스 등록
→ VisionSystemConfig 자동 갱신 → UI 자동 반영
```

### 패턴 2: Factory Pattern
```
vision_factory.create_vision_system()
  → tracker_factory.create_tracker()
  → merger_factory.create_merger()
  → _optimize_shared_resources()  # ReID 공유
```

### 패턴 3: Singleton (ReID)
```
ReIDExtractorSingleton.get_instance()
  → 이미 같은 모델이면 기존 인스턴스 반환
  → GPU 메모리 절약
```

### 패턴 4: Strategy Pattern (Tracker/Merger)
```
VisionAPI
  ├── tracker: VisionTracker (전략 인터페이스)
  │     ├── RFDETRTracker
  │     ├── DummyTracker
  │     └── YOLOSegTracker (우리가 추가)
  └── merger: VisionMerger (전략 인터페이스)
        ├── BEVClusterMerger
        └── AffinityFusionMerger (우리가 추가)
```

---

## 6. 코드 크기 및 복잡도

| 파일 | 라인 수 | 복잡도 | 수정 필요성 |
|------|---------|--------|------------|
| `core/stream_combiner.py` | ~895 | 높음 | EP5 (시각화) |
| `core/vision_api.py` | ~668 | 중간 | 거의 없음 (잘 추상화됨) |
| `vision_config.py` | ~429 | 중간 | EP1 시 자동 처리 |
| `trackers/rfdetr.py` | ~396 | 중간 | 참고용 (새 tracker 작성 시) |
| `mergers/bev_cluster.py` | ~405 | 중간 | EP3 (매칭 개선) |
| `tracker_factory.py` | ~336 | 낮음 | 거의 없음 |
| `trackers/base.py` | ~284 | 낮음 | EP4 (mask 필드) |
| `models/reid_extractor.py` | ~242 | 낮음 | EP2 (모델 교체) |
| `config_registry.py` | ~338 | 중간 | 거의 없음 |

---

## 7. 결론: 확장 전략

TrackStudio는 **매우 잘 설계된 플러그인 아키텍처**를 가지고 있다:

1. **새 Tracker**: 파일 하나 + 데코레이터 2개로 추가 가능
2. **새 Merger**: 파일 하나 + 데코레이터 1개로 추가 가능  
3. **ReID 교체**: `reid_extractor.py` 수정 또는 서브클래스
4. **Data Model 확장**: Optional 필드 추가로 호환성 유지

**우선순위 기반 작업 순서:**
1. (Week 1) 환경 셋업 & 데모 실행 ← **완료**
2. (Week 2) EP1: YOLO-Seg Tracker + EP2: mask-based ReID + EP4: Data Model 확장
3. (Week 3) EP3: Cross-Camera Merger 개선 + 정량 평가
4. (Week 4) EP5: Visualization + EP6: Timeline API

---

## 8. 원본 코드 수정사항

Week 1 환경 셋업 과정에서 원본 TrackStudio에 아래 수정을 적용했다. 상세 내용은 [04_changelog.md](04_changelog.md) 참고.

### 수정 1: `trackers/rfdetr.py` — DeepSORT → ByteTrack 폴백

| 항목 | 내용 |
|------|------|
| **원인** | `trackers` 패키지 2.x에서 `DeepSORTTracker` 제거됨 |
| **수정** | `try/except`로 `ByteTrackTracker` 자동 폴백 |
| **영향** | ByteTrack은 IoU 기반(appearance 미사용). Cross-camera merging에서 별도 ReID를 쓰므로 전체 파이프라인 영향 제한적 |
| **변경 행** | 21~31행 (import), 146~149행 (인스턴스 생성) |

### 알려진 이슈

| 이슈 | 상태 | 대응 |
|------|------|------|
| RF-DETR가 CUDA를 강제 요구 | GPU 미보유 환경에서 추론 불가 | Week 2에서 YOLO-Seg(CPU 지원)로 교체 예정 |
| `trackers` 패키지 버전 미고정 | 향후 재설치 시 API 변경 가능 | `pyproject.toml`에 버전 pin 고려 |

---

*작성일: 2026-04-14*  
*최종 수정: 2026-04-14 — Week 1 수정사항 반영*
