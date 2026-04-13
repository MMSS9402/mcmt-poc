# 05. 환경 세팅 & 실행 가이드

## 시스템 요구사항

| 항목 | 최소 | 권장 |
|------|------|------|
| Python | 3.10+ | 3.11 |
| GPU | 없어도 됨 (CPU fallback) | CUDA GPU (RTX 3060+) |
| RAM | 8GB | 16GB+ |
| Docker | 필요 (MediaMTX 서버용) | Docker Compose |
| FFmpeg | 필요 (테스트 스트림용) | HW 가속 지원 빌드 |
| OS | Linux, macOS | Ubuntu 22.04+ |

---

## 1단계: Conda 환경 생성

Anaconda/Miniconda 기존 환경과 패키지 충돌을 방지하기 위해 **반드시 별도 환경을 생성**한다.

```bash
conda create -n trackstudio python=3.11 -y
conda activate trackstudio
```

> **주의**: 기존 base 환경에서 설치하면 numpy/scipy/matplotlib 등의 바이너리 호환 문제가 발생한다.

---

## 2단계: TrackStudio 설치

```bash
cd mcmt-poc/trackstudio
pip install -e .
```

설치되는 주요 패키지:

| 패키지 | 용도 | 크기 |
|--------|------|------|
| `torch` + `torchvision` | 딥러닝 프레임워크 | ~2.5GB |
| `rfdetr` | Object Detection (RF-DETR) | ~355MB (모델 첫 실행 시 다운로드) |
| `torchreid` | ReID feature extraction (OSNet) | ~11MB (모델 첫 실행 시 다운로드) |
| `trackers` | ByteTrack/SORT tracking | 경량 |
| `supervision` | Detection 데이터 구조 | 경량 |
| `fastapi` + `uvicorn` | 웹 서버 | 경량 |
| `aiortc` | WebRTC 스트리밍 | 경량 |
| `opencv-python` | 영상 처리 | ~50MB |

### 설치 확인

```bash
python -c "
import trackstudio as ts
print('버전:', ts.__version__)
print('Trackers:', ts.list_trackers())
print('Mergers:', ts.list_mergers())
"
```

기대 출력:
```
버전: 0.1.0
Trackers: ['rfdetr', 'dummy']
Mergers: ['bev_cluster']
```

---

## 3단계: GPU 설정 (선택)

### GPU가 있는 경우

RF-DETR 추론과 ReID feature 추출이 GPU에서 실행되어 **10~20배 빨라진다.**

```bash
# CUDA 버전 확인
nvidia-smi

# PyTorch CUDA 확인
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### GPU가 없는 경우

- ReID(TorchReID)는 CPU에서도 동작한다.
- RF-DETR는 **CUDA를 강제**하므로 GPU 없이는 추론 불가 → `dummy` tracker 사용.
- Week 2에서 YOLO-Seg로 교체하면 CPU에서도 추론 가능.

```bash
# GPU 없이 테스트: dummy tracker 사용
trackstudio run -c test_config.json --tracker dummy
```

---

## 4단계: MediaMTX 서버 (Docker)

TrackStudio는 RTSP/RTMP 스트림을 입력으로 받는다. MediaMTX가 스트림 서버 역할을 한다.

```bash
# Docker 설치 확인
docker --version

# MediaMTX 서버 시작
cd mcmt-poc/trackstudio
docker compose up -d mediamtx

# 상태 확인
docker compose logs mediamtx
```

MediaMTX 엔드포인트:
- RTSP: `rtsp://localhost:8554/`
- RTMP: `rtmp://localhost:1935/`
- HLS: `http://localhost:8888/`
- WebRTC: `http://localhost:8889/`
- API: `http://localhost:9997/`

종료:
```bash
docker compose down
```

---

## 5단계: 테스트 비디오 준비

### 방법 A: Kaggle 데이터셋 (권장)

TrackStudio 공식 테스트에 사용되는 데이터셋:

**Large Scale Multi-Camera Detection Dataset**  
https://www.kaggle.com/datasets/aryashah2k/large-scale-multicamera-detection-dataset

```bash
# 1. Kaggle에서 비디오 다운로드 (로그인 필요)
# 2. 비디오 2개를 다음 경로에 배치:
mkdir -p trackstudio/tests/videos
cp <다운로드경로>/video1.mp4 trackstudio/tests/videos/cam1.mp4
cp <다운로드경로>/video2.mp4 trackstudio/tests/videos/cam2.mp4
```

> **주의**: 파일명은 `cam1.mp4`, `cam2.mp4`이지만 TrackStudio 내부에서는 `camera0`, `camera1`로 매핑된다.

### 방법 B: 비디오 없이 테스트 패턴

비디오 파일이 없으면 FFmpeg가 자동으로 컬러 테스트 패턴을 생성한다. (사람 감지는 안 됨, 스트리밍 동작 확인용)

### 방법 C: 정량 평가용 데이터셋

발표에서 사용할 정량 평가 데이터셋은 [docs/datasets.md](datasets.md) 참고:

| 데이터셋 | 크기 | 용도 | 다운로드 |
|----------|------|------|----------|
| MOT17 | 5.5GB | 단일카메라 Detection+Tracking 검증 | [motchallenge.net](https://motchallenge.net/data/MOT17/) |
| Market-1501 | 350MB | ReID 모델 성능 검증 (Rank-1, mAP) | [Google Drive](https://drive.google.com/uc?id=0B8-rUzbwVRk0c054eEozWG9COHM) |
| WILDTRACK | 6.8GB | 야외 멀티카메라 + BEV 검증 | [EPFL](https://www.epfl.ch/labs/cvlab/data/data-wildtrack/) |
| AI City 2024 | scene별 선택 | 실내 멀티카메라 + 평면도 | [HuggingFace](https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces) |

---

## 6단계: 실행

### A. 전체 파이프라인 (Docker + 스트림 + TrackStudio)

```bash
cd mcmt-poc/trackstudio
conda activate trackstudio

# 1. MediaMTX 시작
docker compose up -d mediamtx

# 2. 테스트 스트림 시작 (비디오 → RTSP)
./test_mediamtx.sh
# 또는 개별 실행:
# ./tests/stream_camera0_ffmpeg.sh &
# ./tests/stream_camera1_ffmpeg.sh &

# 3. TrackStudio 실행
trackstudio run -c test_config.json --vision-fps 10

# 4. 브라우저에서 열기
# http://localhost:8000
```

### B. Dummy Tracker로 테스트 (GPU 불필요)

```bash
trackstudio run -c test_config.json --tracker dummy
```

### C. Python API로 실행

```python
import trackstudio as ts

app = ts.launch(
    rtsp_streams=[
        "rtsp://localhost:8554/camera0",
        "rtsp://localhost:8554/camera1"
    ],
    camera_names=["Front Camera", "Side Camera"],
    tracker="rfdetr",   # 또는 "dummy"
    merger="bev_cluster",
    vision_fps=10.0,
    server_port=8000,
)
```

### D. 설정 파일 (test_config.json)

```json
{
    "rtsp_streams": [
        "rtsp://localhost:8554/camera0",
        "rtsp://localhost:8554/camera1"
    ],
    "camera_names": ["Test Camera 0", "Test Camera 1"],
    "tracker": "rfdetr",
    "merger": "bev_cluster",
    "calibration_file": "calibration_data.json",
    "vision_fps": 10.0
}
```

---

## 트러블슈팅

### numpy 바이너리 호환 에러

```
ValueError: numpy.dtype size changed, may indicate binary incompatibility
```

**원인**: Anaconda base 환경의 scipy/matplotlib가 새 numpy와 호환 안 됨.  
**해결**: 반드시 별도 conda 환경을 만들어서 설치.

```bash
conda create -n trackstudio python=3.11 -y
conda activate trackstudio
pip install -e .
```

### DeepSORTTracker import 에러

```
ImportError: cannot import name 'DeepSORTTracker' from 'trackers'
```

**원인**: `trackers>=2.x`에서 DeepSORT가 제거됨.  
**해결**: 이미 패치 적용됨 — `rfdetr.py`에서 자동으로 `ByteTrackTracker`로 폴백.

### RF-DETR CUDA 에러

```
RuntimeError: The NVIDIA driver on your system is too old
```

**원인**: RF-DETR가 CUDA를 강제하는데 GPU 드라이버가 PyTorch와 호환 안 됨.  
**해결**: 
- GPU 드라이버 업데이트, 또는
- `--tracker dummy`로 우회, 또는
- Week 2에서 YOLO-Seg(CPU 지원)로 교체

### MediaMTX 연결 실패

```
Stream 0 failed to open immediately
```

**원인**: Docker의 MediaMTX가 아직 준비 안 됨.  
**해결**: `docker compose up -d mediamtx` 후 5초 대기. `docker compose logs mediamtx`로 상태 확인.

---

*작성일: 2026-04-14*
