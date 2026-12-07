import sys, time, torch
import torch._dynamo.config as dynamo_config
from transformers import AutoTokenizer
from engine.qwen import Qwen
from engine.kv import generate_kv
from engine.batch import generate_static
from engine.quant import quantize_model

for key in ("recompile_limit", "cache_size_limit"):
    if hasattr(dynamo_config, key):
        setattr(dynamo_config, key, 32)

NAME, N = "Qwen/Qwen3-0.6B", 200
prompt = sys.argv[1] if len(sys.argv) > 1 else "The best poker players know that"

tok = AutoTokenizer.from_pretrained(NAME)
ids = tok(prompt, return_tensors="pt").input_ids.cuda()
model = Qwen.from_pretrained(NAME, dtype=torch.float16).cuda()
model_int8 = quantize_model(Qwen.from_pretrained(NAME, dtype=torch.float16)).cuda()

runs = [
    ("KV cache only", lambda: generate_kv(model, ids, N)[0]),
    ("+ CUDA graph", lambda: generate_static(model, [ids], N, mode="graph")[0]),
    ("+ torch.compile", lambda: generate_static(model, [ids], N, mode="compiled")[0]),
    ("+ INT8 weights", lambda: generate_static(model_int8, [ids], N, mode="compiled")[0]),
]

print("Warming up (first compile takes a minute)...")
for _, fn in runs:
    fn()

print(f"\nPrompt: {prompt!r}, {N} new tokens, Qwen3-0.6B fp16 on {torch.cuda.get_device_name(0)}\n")
base = None
for name, fn in runs:
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    rate = N / (time.perf_counter() - t)
    base = base or rate
    print(f"{name:<18} {rate:6.0f} tok/s   {rate / base:4.1f}x")

print("\nOutput:\n" + tok.decode(out[ids.size(1):], skip_special_tokens=True))
