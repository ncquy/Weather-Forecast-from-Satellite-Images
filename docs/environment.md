# Reference environment

The selected model was trained and evaluated in this environment:

| Component | Version |
|---|---|
| Python | 3.13.5 |
| PyTorch | 2.15.0+cu132 |
| torchvision | 0.29.2+cu132 |
| NumPy | 2.5.4 |
| pandas | 3.1.1 |
| Pillow | 13.0.0 |
| Training GPU | NVIDIA RTX 6000 Ada Generation, 48 GB |

`requirements.txt` declares compatible minimum versions. CUDA-enabled PyTorch wheels and driver compatibility vary by system; install the PyTorch build that matches the available CUDA driver before installing this project. Training is seeded, but exact floating-point predictions can vary slightly across GPU models, CUDA/cuDNN versions, and PyTorch releases.

The competition submission CSV is retained as the exact scored artifact. The 111 MB trained model checkpoint is local-only because GitHub's ordinary per-file limit is 100 MB; `scripts/train_submission.py` rebuilds it from the labeled data and torchvision pretrained weights.
