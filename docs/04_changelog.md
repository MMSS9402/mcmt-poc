# 04. 원본 코드 수정 기록 (Changelog)

> TrackStudio 원본 레포에서 수정한 사항을 추적한다.  
> 원본: https://github.com/playbox-dev/trackstudio (commit 기준: 초기 clone 시점)

---

## 수정 파일 목록

| # | 파일 | 유형 | 요약 |
|---|------|------|------|
| 1 | `trackstudio/trackers/rfdetr.py` | 버그 호환성 패치 | `DeepSORTTracker` → `ByteTrackTracker` 폴백 |

---

## 수정 1: rfdetr.py — DeepSORT → ByteTrack 폴백

**파일**: `trackstudio/trackstudio/trackers/rfdetr.py`  
**이유**: Roboflow의 `trackers` 패키지가 `2.x`로 메이저 업데이트되면서 `DeepSORTTracker` 클래스가 제거됨. TrackStudio의 `pyproject.toml`은 `trackers` 버전을 고정하지 않아 최신(2.x)이 설치되고, import 시 `ImportError` 발생.

### 변경 부분 A: import 구문 (21~31행)

**원본:**
```python
# Import DeepSORT - FAIL if not available (no fallbacks)
from trackers import DeepSORTTracker

logger.info("✅ Using DeepSORTTracker from trackers package")
```

**수정:**
```python
# Import tracker - use ByteTrack as DeepSORT was removed in trackers>=2.x
try:
    from trackers import DeepSORTTracker

    _TRACKER_CLASS = DeepSORTTracker
    logger.info("✅ Using DeepSORTTracker from trackers package")
except ImportError:
    from trackers import ByteTrackTracker

    _TRACKER_CLASS = ByteTrackTracker
    logger.info("✅ Using ByteTrackTracker from trackers package (DeepSORT unavailable)")
```

**설명**: `DeepSORTTracker`를 먼저 시도하고, 없으면 `ByteTrackTracker`로 폴백. 어떤 클래스가 선택되었는지 `_TRACKER_CLASS` 모듈 변수에 저장.

### 변경 부분 B: tracker 인스턴스 생성 (146~149행)

**원본:**
```python
self.trackers[camera_id] = DeepSORTTracker(feature_extractor=self.reid_extractor)
```

**수정:**
```python
if _TRACKER_CLASS.__name__ == "DeepSORTTracker":
    self.trackers[camera_id] = _TRACKER_CLASS(feature_extractor=self.reid_extractor)
else:
    self.trackers[camera_id] = _TRACKER_CLASS()
```

**설명**: `DeepSORTTracker`는 `feature_extractor` 인자를 받지만, `ByteTrackTracker`는 IoU 기반이라 feature extractor가 필요 없다. 클래스에 따라 생성자 호출을 분기.

### 영향 범위

- ByteTrack은 IoU 기반 매칭만 사용하므로, DeepSORT 대비 appearance 기반 매칭이 없다.
- 단, cross-camera merging 단계에서 별도로 ReID feature를 사용하므로 전체 파이프라인에는 큰 영향 없음.
- 향후 YOLO-Seg 기반 커스텀 tracker를 만들면 이 파일 자체를 대체할 예정.

---

## 향후 추가될 수정사항

아래는 로드맵에 따라 향후 수정/추가될 파일 목록이다.

| 파일 | 예정 수정 | 시기 |
|------|----------|------|
| `trackers/base.py` | `Detection`, `Track`에 `mask` 필드 추가 | Week 2 |
| `models/reid_extractor.py` | mask 기반 crop 지원 | Week 2-3 |
| `mergers/bev_cluster.py` | affinity 계산에 ReID weight 조정 | Week 3 |
| `core/stream_combiner.py` | mask overlay 시각화 | Week 3 |
| 신규: `trackers/yoloseg.py` | YOLO-Seg 기반 커스텀 tracker | Week 2 |

---

*작성일: 2026-04-14*  
*최종 수정: 2026-04-14*
