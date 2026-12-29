from transformers import AutoModelForCausalLM
from peft import PeftModel
import torch, sys

out = sys.argv[1] if len(sys.argv) > 1 else "./merged_model"
adapter_dir = sys.argv[2] if len(sys.argv) > 2 else "."
base = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
m = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
m = PeftModel.from_pretrained(m, adapter_dir)
m = m.merge_and_unload()
m.save_pretrained(out, safe_serialization=True, max_shard_size="2GB")
print("merged saved to", out)
