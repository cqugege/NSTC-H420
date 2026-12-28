# -*- coding: utf-8 -*-
"""Smoke-test TOPIQ-NR, MUSIQ and NIMA offline from D-drive cache."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _env  # noqa: F401  (must precede torch/pyiqa)

import torch
import pyiqa

BASE = Path(__file__).resolve().parent.parent
IMG = Path(r"D:\2026_04_13_output_iqa\patch_images\精选\S0001.jpg")

print("TORCH_HOME:", __import__("os").environ["TORCH_HOME"])
print("HF_HOME:", __import__("os").environ["HF_HOME"])
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

for name in ["topiq_nr", "musiq", "nima"]:
    m = pyiqa.create_metric(name, as_loss=False, device="cuda")
    s = m(str(IMG))
    print(f"{name}: loaded, score={float(s.reshape(-1)[0]):.6f}, net={type(m.net).__name__}")
