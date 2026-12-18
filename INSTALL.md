# 실행 환경

측정에 사용한 환경입니다(논문 부록 표와 같음). 대상마다 환경이 다릅니다.

| 측정 | 환경 |
|---|---|
| Qwen2.5-VL-3B (PyTorch) | Python 3.10, PyTorch 2.3.0+cu121, transformers 4.49.0, NVIDIA A100-SXM4-80GB |
| Gemma 4 (PyTorch) | Python 3.10, PyTorch 2.11.0+cu128, transformers 5.20.2, NVIDIA A100-SXM4-80GB |
| SDXL VAE · FLUX.1-schnell | Python 3.10, PyTorch 2.11.0+cu128, diffusers 0.41.0, transformers 5.20.2, lpips 0.1.4, scikit-image 0.25.2, NVIDIA A100-SXM4-80GB |
| TensorRT (A100) | TensorRT 10.13.3.9 |
| 엣지 보드 | Jetson Orin Nano Super 개발자 키트 8GB, L4T R36.4.7, TensorRT 10.3.0.30, 15W 전원 모드 |

예시 (Qwen2.5-VL 환경):

```bash
pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.49.0 accelerate pillow qwen-vl-utils
```

예시 (확산 모델 · Gemma 4 환경):

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install diffusers==0.41.0 transformers==5.20.2 lpips==0.1.4 scikit-image==0.25.2 accelerate pillow
```
