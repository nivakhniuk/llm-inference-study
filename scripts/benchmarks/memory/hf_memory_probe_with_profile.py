import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM
from torch.profiler import profile, ProfilerActivity

MAIN_FOLDER_PATH = "/home-local/work/ivakhniuk/llm-inference-study/"

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForMultimodalLM.from_pretrained(
    MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="auto"
)

messages = [{"role": "user", "content": [{"type": "text", "text": "Explain cauchy sequences as if I am a beginner to calculus."}]}]

inputs = processor.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True,
    return_dict=True, return_tensors="pt", enable_thinking=False,
).to(model.device)

torch.cuda.synchronize()
torch.cuda.empty_cache()

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    profile_memory=True,
    record_shapes=True,
    with_stack=True
) as prof:
    result = model.generate(
        **inputs,
        min_new_tokens=1024,
        max_new_tokens=1024,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=True
    )

    torch.cuda.synchronize()

prof.export_memory_timeline(
    f"{MAIN_FOLDER_PATH}results/raw/memory/hf_memory_timeline.html",
    device="cuda:0"
)