# import os
# os.environ["HF_HUB_OFFLINE"] = "1"   # re-enable after the cache is complete (must come before importing transformers)

import time
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto"
)
print("device:", model.device, "| dtype:", model.dtype)
print("GPU memory (GiB):", torch.cuda.memory_allocated() / 2**30)

messages = [{"role": "user", "content": [{"type": "text", "text": "Explain what a KV cache is in two sentences."}]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt", enable_thinking=False,
).to(model.device)

torch.cuda.synchronize()
t0 = time.time()
outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False)
torch.cuda.synchronize()
dt = time.time() - t0

n_in = inputs["input_ids"].shape[-1]
n_new = outputs.shape[-1] - n_in
print(processor.decode(outputs[0][n_in:], skip_special_tokens=True))
print(f"{n_new} tokens in {dt:.2f}s = {n_new / dt:.1f} tokens/s")
