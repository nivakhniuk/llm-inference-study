import time
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

from torch.profiler import profile, ProfilerActivity

MAIN_FOLDER_PATH = "/home-local/work/ivakhniuk/llm-inference-study/"

PROFILE = False
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto"
)
print("device:", model.device, "| dtype:", model.dtype)
print("GPU memory (GiB):", torch.cuda.memory_allocated() / 2**30)

messages = [{"role": "user", "content": [{"type": "text", "text": "Explain cauchy sequences as if I am a beginner to calculus."}]}]
inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt", enable_thinking=False,
).to(model.device)

torch.cuda.synchronize()

if PROFILE:
    torch.cuda.memory._record_memory_history(
        max_entries = 100_000
    )

# Resetting cache, peak and accumulated memory
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
torch.cuda.reset_accumulated_memory_stats()

# Collect & print starting stats
start_memory_allocated = torch.cuda.memory_allocated()
start_memory_reserved = torch.cuda.memory_reserved()

start_free, start_total = torch.cuda.mem_get_info()
start_used = start_total - start_free
start_used_fct = torch.cuda.device_memory_used()
print(f"Total-free: {start_used}, and Used (via fct): {start_used_fct}")


start_max_memory_allocated = torch.cuda.max_memory_allocated()
start_max_memory_reserved = torch.cuda.max_memory_reserved()

start_stats = torch.cuda.memory_stats()
start_summary = torch.cuda.memory_summary()
print(start_summary)

# Set Timer and perform Generation
t0 = time.perf_counter()

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    profile_memory=True,
    record_shapes=True,
    with_stack=True
) as prof:
    outputs = model.generate(
        **inputs,
        max_new_tokens=32
    )
prof.export_memory_timeline(
    f"{MAIN_FOLDER_PATH}hf_memory_timeline.html",
    device="cuda:0"
)

#generation
result = model.generate(**inputs, min_new_tokens=1024, max_new_tokens=1024, do_sample=False, use_cache=True, return_dict_in_generate=True)

torch.cuda.synchronize() #end GPU sync before collecting end-of-generation statistics
dt = time.perf_counter() - t0

outputs = result.sequences
cache = result.cache

# Collect & print ending stats
end_memory_allocated = torch.cuda.memory_allocated()
end_memory_reserved = torch.cuda.memory_reserved()
end_free, end_total = torch.cuda.mem_get_info()
end_used = end_total - end_free

end_max_memory_allocated = torch.cuda.max_memory_allocated()
end_max_memory_reserved = torch.cuda.max_memory_reserved()

end_stats = torch.cuda.memory_stats()
end_summary = torch.cuda.memory_summary()
print(end_summary)

if PROFILE:
    torch.cuda.memory._dump_snapshot(f"{MAIN_FOLDER_PATH}/results/raw/memory/memory_usage.pickle")
    torch.cuda.memory._record_memory_history(
        enabled = None
    )

# Display the output & stats
n_in = inputs["input_ids"].shape[-1]
n_new = outputs.shape[-1] - n_in
print(processor.decode(outputs[0][n_in:], skip_special_tokens=True))
print(f"{n_new} tokens in {dt:.2f}s = {n_new / dt:.1f} tokens/s")

MiB = 2**20

print(f"Additional allocated memory at end: {(end_memory_allocated - start_memory_allocated) / MiB} MiB")

print(f"Peak additional allocated memory: {(end_max_memory_allocated - start_memory_allocated) / MiB} MiB")

print(f"Additional reserved memory at end: {(end_memory_reserved - start_memory_reserved) / MiB} MiB")


print(f"Cache related :\n {type(cache)}")
for i, layer in enumerate(cache.layers):
    print(i, type(layer).__name__)

def memory_bytes(data):
    if isinstance(data, torch.Tensor):
        return data.numel() * data.element_size()

    if isinstance(data, dict):
        return sum(memory_bytes(x) for x in data.values())

    if isinstance(data, (list, tuple)):
        return sum(memory_bytes(x) for x in data)

    return 0

kv_bytes = 0
recurrent_bytes = 0
conv_bytes = 0

for layer in cache.layers:

    if hasattr(layer, "keys"):
        kv_bytes += memory_bytes(layer.keys)
        kv_bytes += memory_bytes(layer.values)

    if hasattr(layer, "recurrent_states"):
        recurrent_bytes += memory_bytes(layer.recurrent_states)

    if hasattr(layer, "conv_states"):
        conv_bytes += memory_bytes(layer.conv_states)

MiB = 2**20

print(f"KV cache:        {kv_bytes / MiB:.4f} MiB")
print(f"GDN recurrent:   {recurrent_bytes / MiB:.4f} MiB")
print(f"GDN convolution: {conv_bytes / MiB:.4f} MiB")
print(f"GDN total:       {(recurrent_bytes + conv_bytes) / MiB:.4f} MiB")