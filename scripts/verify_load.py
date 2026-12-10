"""Verify offline model load with transformers 4.57.1."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = "/root/rivermind-data/models/models/Qwen--Qwen2.5-1.5B-Instruct/snapshots/master"
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16)
n = sum(p.numel() for p in model.parameters()) / 1e9
print(f"MODEL_LOAD_OK params={n:.2f}B dtype={model.dtype}")
