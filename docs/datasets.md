# 09. 테스트 데이터셋 가이드

## 개요

Multi-Camera Person Re-ID & Tracking 시스템을 단계별로 검증하기 위해 4개의 오픈 데이터셋을 사용한다. 각 데이터셋은 파이프라인의 서로 다른 부분을 검증한다.

## 데이터셋 비교

| 데이터셋 | 크기 | 카메라 | 뷰 겹침 | 환경 | 평면도/맵 | 용도 |
|----------|------|--------|---------|------|-----------|------|
| MOT17 | 5.5GB | 단일 | - | 야외 | X | Detection + Tracking 검증 |
| Market-1501 | 350MB | 6대 (crop) | 비겹침 | 야외 | X | 비겹침 카메라 간 ReID 매칭 검증 |
| WILDTRACK | 6.8GB | 7대 | 겹침 | 야외 광장 | Ground plane 좌표 | 겹치는 뷰 MCMT + BEV 시각화 |
| AI City 2024 | ~217GB (scene별 가능) | 212대 | 겹침+비겹침 | 실내 건물 | 월드 좌표 + 건물 레이아웃 | 실내 MCMT + 평면도 경로 시각화 |

---

## 1. MOT17 — 단일 카메라 Detection + Tracking

### 용도
- Person Detection 모델의 정확도 확인
- Single-Camera Tracking (ByteTrack, BoT-SORT) 성능 검증
- MOTA, IDF1, HOTA 등 표준 지표로 정량 평가

### 데이터 상세
- **크기**: ~5.5GB
- **내용**: 보행자 감지/추적 영상 14개 시퀀스, Ground Truth 포함
- **해상도**: 다양 (640x480 ~ 1920x1080)
- **FPS**: 25~30
- **장점**: 가장 널리 사용되는 MOT 벤치마크, Ground Truth로 정확도 측정 가능

### 다운로드
```bash
# 공식 사이트에서 다운로드
# https://motchallenge.net/data/MOT17/
wget https://motchallenge.net/data/MOT17.zip
unzip MOT17.zip -d data/
```

### 디렉토리 구조
```
MOT17/
├── train/
│   ├── MOT17-02-DPM/
│   │   ├── det/          # Detection 결과
│   │   ├── gt/           # Ground Truth
│   │   ├── img1/         # 프레임 이미지
│   │   └── seqinfo.ini   # 시퀀스 정보
│   ├── MOT17-04-DPM/
│   └── ...
└── test/
    └── ...
```

### Ground Truth 형식
```
<frame_id>, <track_id>, <bb_left>, <bb_top>, <bb_width>, <bb_height>, <conf>, <class>, <visibility>
1, 1, 912, 484, 97, 109, 0, 1, 0.25
```

---

## 2. Market-1501 — 비겹침 카메라 간 ReID

### 용도
- ReID 모델이 서로 다른 카메라에서 같은 사람을 올바르게 매칭하는지 확인
- 6대 카메라 (비겹침) 환경에서의 cross-camera appearance matching 검증
- Rank-1 accuracy, mAP 등 ReID 표준 지표로 정량 평가

### 데이터 상세
- **크기**: ~350MB (가벼움)
- **내용**: 6대 카메라로 촬영한 1,501명의 32,668개 bounding box crop
- **해상도**: 128x64 (person crop)
- **카메라**: 6대 (비겹침, 서로 다른 위치에 설치)
- **장점**: 가볍고 빠르게 다운로드, ReID 기본 벤치마크

### 다운로드
```bash
pip install gdown
gdown https://drive.google.com/uc?id=0B8-rUzbwVRk0c054eEozWG9COHM
unzip Market-1501-v15.09.15.zip -d data/
```

### 디렉토리 구조
```
Market-1501-v15.09.15/
├── bounding_box_train/    # 12,936 이미지 (학습용)
├── bounding_box_test/     # 19,732 이미지 (테스트용, gallery)
├── query/                 # 3,368 이미지 (검색 쿼리)
├── gt_query/              # Ground Truth
└── readme.txt
```

### 이미지 이름 규칙
```
0001_c1s1_000015_00.jpg
│     │ │  │       │
│     │ │  │       └── bbox index (같은 프레임에서 여러 bbox일 때)
│     │ │  └────────── frame number
│     │ └───────────── sequence number
│     └─────────────── camera ID (c1 = 카메라 1)
└───────────────────── person ID (0001 = 1번 사람)
```

### 테스트 방법
1. `query/`에서 이미지 하나 선택 (예: 0001_c1s1_000015_00.jpg)
2. ReID 모델로 feature 추출
3. `bounding_box_test/` 전체의 feature와 cosine similarity 계산
4. 유사도 순으로 정렬 → 같은 ID가 상위에 올라오는지 확인
5. Rank-1: 가장 유사한 이미지가 같은 사람인 비율
6. mAP: 전체 매칭 품질을 종합한 지표

---

## 3. WILDTRACK — 야외 Multi-Camera (겹치는 뷰)

### 용도
- 겹치는 뷰 환경에서의 Multi-Camera Tracking 검증
- 카메라 캘리브레이션 + geometry 기반 매칭 실험
- Bird's Eye View (BEV) 위 경로 시각화

### 데이터 상세
- **크기**: ~6.8GB (annotated frames + annotations)
- **내용**: 야외 광장에서 7대 GoPro 카메라로 촬영
- **해상도**: 1920x1080
- **FPS**: 10 (2fps로 annotation)
- **프레임 수**: 400개 annotated frames (7대 카메라 × 400 = 2,800 이미지)
- **카메라 뷰**: 7대 모두 겹치는 시야 (같은 사람이 동시에 여러 카메라에 보임)
- **장점**: 실제 카메라 7대 환경, 완전한 캘리브레이션 데이터 제공

### 다운로드
```bash
# 공식 사이트에서 annotated dataset 다운로드
# https://www.epfl.ch/labs/cvlab/data/data-wildtrack/
wget <Wildtrack_dataset_full.zip URL>
unzip Wildtrack_dataset_full.zip -d data/wildtrack/
```

### 디렉토리 구조
```
Wildtrack_dataset/
├── Image_subsets/
│   ├── C1/                # 카메라 1 프레임
│   ├── C2/                # 카메라 2 프레임
│   ├── ...
│   └── C7/                # 카메라 7 프레임
├── annotations_positions/ # JSON annotation 파일
│   ├── 00000000.json
│   ├── 00000005.json
│   └── ...
├── calibrations/          # 카메라 캘리브레이션
│   ├── extrinsic/         # 외부 파라미터
│   └── intrinsic/         # 내부 파라미터
└── ...
```

### Annotation 형식 (JSON)
```json
[
  {
    "personID": 0,
    "positionID": 34567,
    "views": [
      {"viewNum": 0, "xmin": 100, "ymin": 50, "xmax": 200, "ymax": 300},
      {"viewNum": 1, "xmin": 450, "ymin": 80, "xmax": 550, "ymax": 330}
    ]
  }
]
```

각 사람의 월드 좌표 (positionID → grid 좌표 변환 가능)와 각 카메라에서의 bounding box가 제공된다.

### Ground Plane 좌표계
- 480×1440 grid, 원점 (-300, -90, 0) cm
- `positionID`로 grid 위의 위치를 인코딩
- 이를 통해 BEV 맵 위에 사람의 위치 및 이동 경로 표시 가능

### 캘리브레이션 활용
```python
import json
import numpy as np

# Intrinsic 파라미터 로드
with open("calibrations/intrinsic/intr_C1.xml") as f:
    K = ...  # 3x3 camera matrix

# Extrinsic 파라미터 로드
with open("calibrations/extrinsic/extr_C1.xml") as f:
    rvec, tvec = ...  # rotation, translation

# 월드 좌표 → 이미지 좌표 변환
world_point = np.array([x_world, y_world, 0.0])  # ground plane
image_point = project(K, rvec, tvec, world_point)
```

---

## 4. AI City Challenge 2024 — 실내 건물 (평면도 포함)

### 용도
- 실내 건물 환경에서의 Multi-Camera Tracking 검증
- 건물 평면도 위에 사람 이동 경로 시각화 (**Verkada Unified Timeline과 가장 유사**)
- 겹침 + 비겹침 뷰가 혼합된 현실적 환경 테스트
- HOTA 지표로 정량 평가

### 데이터 상세
- **크기**: 전체 ~217GB (depth map 제외 시 훨씬 작음). Scene별 선택 다운로드 가능
- **내용**: NVIDIA Omniverse로 생성한 합성 데이터
- **해상도**: 1080p @ 30fps
- **Scene**: 90개 multi-camera scene (train 40, val 20, test 30)
- **카메라**: scene당 다수 (전체 212대)
- **환경**: warehouse, hospital, retail, office 등 실내 건물 레이아웃
- **Person ID**: 2,481명
- **라이선스**: CC-BY 4.0 (상업적 사용 가능)
- **장점**: 건물 내부 레이아웃, 월드 좌표 제공, NVIDIA 공식 벤치마크

### 다운로드
```bash
# HuggingFace에서 직접 다운로드 (로그인 불필요)
# 전체: https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces
# 일부 scene만 선택 다운로드 가능

# Train set
# https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2024/train

# Val set (평가용, GT 포함)
# https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces/tree/main/MTMC_Tracking_2024/val

# huggingface-cli 사용 (추천)
pip install huggingface_hub
huggingface-cli download nvidia/PhysicalAI-SmartSpaces \
    --include "MTMC_Tracking_2024/val/scene_061/*" \
    --local-dir data/aicity/
```

### 디렉토리 구조
```
MTMC_Tracking_2024/
├── train/
│   ├── scene_001/
│   │   ├── videos/
│   │   │   ├── camera_0001.mp4
│   │   │   ├── camera_0002.mp4
│   │   │   └── ...
│   │   ├── ground_truth.json
│   │   └── calibration.json
│   └── ...
└── val/
    └── ...
```

### 제공 정보
- **Camera Matrix**: 각 카메라의 3×4 projection matrix
- **Homography**: 각 카메라의 3×3 homography matrix (바닥면 투영)
- **Ground Truth**: person ID, bounding box, **월드 좌표 (xworld, yworld)**
- **건물 레이아웃**: scene별 실내 구조 정보

### Ground Truth 형식
```
<camera_id> <obj_id> <frame_id> <xmin> <ymin> <width> <height> <xworld> <yworld>
```

### 평면도 위 경로 시각화
Ground Truth의 `xworld`, `yworld`를 사용하면 건물 평면도 위에 사람의 이동 경로를 직접 그릴 수 있다:

```python
import matplotlib.pyplot as plt

# person별 궤적
for person_id, trajectory in person_trajectories.items():
    xs = [t['xworld'] for t in trajectory]
    ys = [t['yworld'] for t in trajectory]
    plt.plot(xs, ys, label=f"Person {person_id}")

plt.title("Building Floor Plan - Person Trajectories")
plt.xlabel("X (world)")
plt.ylabel("Y (world)")
plt.legend()
plt.savefig("floor_plan_trajectories.png")
```

---

## 단계별 사용 계획

```
Step 3  → MOT17          : 단일 카메라 Detection + Tracking 파이프라인 검증
Step 4  → Market-1501    : ReID 모델 단독 성능 검증 (비겹침 카메라 간 매칭)
Step 5A → WILDTRACK      : 야외 Multi-Camera + BEV 경로 시각화
Step 5B → AI City 2024   : 실내 건물 Multi-Camera + 평면도 위 경로 시각화
Step 6  → AI City 2024   : Verkada 스타일 Unified Timeline 구현
```

---

## 추가 참고 데이터셋

필요에 따라 추가로 활용할 수 있는 데이터셋:

| 데이터셋 | 특징 | URL |
|----------|------|-----|
| MTMMC (CVPR 2024) | 16대 카메라, 겹침+비겹침, 캠퍼스+공장, 3D 레이아웃 도면 | https://sites.google.com/view/mtmmc |
| SCOUT (EPFL 2025) | 25대 카메라, 실내, **3D scene mesh** 제공 (가장 상세한 공간 정보) | https://scout.epfl.ch/ |
| MMPTRACK (ICCV 2021) | 실내 5종 환경, 캘리브레이션+공간 크기, 6대 카메라 | iccv2021mmp@outlook.com |
| AI City 2025 | 2024 확장판, 504대 카메라, robot 포함, 3D bbox | HuggingFace 동일 repo |
| DukeMTMC-reID | Market-1501과 유사, 8대 카메라, 겨울 환경 | Google Drive |
| MSMT17 | 15대 카메라, 4,101명, 가장 어려운 ReID 벤치마크 | 요청 필요 |
