# R5 Student 14B Math & Physics Reasoning SFT (LoRA)

- **Base model**: `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` (14.84B, MIT, Qwen2.5 architecture)
- **Adapter**: LoRA (`r=32`, `alpha=64`, target q/k/v/o/gate/up/down projections), self-trained by Yingbo Hao (@bo117)
- **Purpose**: Math and physics reasoning inner capability (chain-of-thought quality), trained on rigorously program-verified and AI-audited teacher chains.

## Data & verification
- Teacher reasoning chains distilled from public API models on dedicated gift-token quota, filtered per item by exact answer match against training-source gold answers, anti-loop checks, and strict per-item AI review (no test problems from evaluation benchmarks are included).
- Evaluated under a pre-registered, frozen held-out set (**H2**, N=231, never used in training; greedy pass@1, max_new_tokens=4096, single generation each for pre and post).

### Held-out H2 paired results (self-run, unified offline judge)
| Subset | Pre (base) | Post (SFT) | Δ count | b / c | McNemar exact p |
|---|---|---|---|---|---|
| 整体 | 176/231 (76.19%) | 173/231 (74.89%) | -3 题 | 30/33 | 0.8013 |
| 数学合计 | 126/160 (78.75%) | 133/160 (83.13%) | +7 题 | 24/17 | 0.3489 |
| GSM8K | 70/80 (87.50%) | 70/80 (87.50%) | +0 题 | 8/8 | 1 |
| 竞赛数学 | 56/80 (70.00%) | 63/80 (78.75%) | +7 题 | 16/9 | 0.2295 |
| 物理 | 50/71 (70.42%) | 40/71 (56.34%) | -10 题 | 6/16 | 0.05248 |

## Files & usage
- Weights file `adapter_model.safetensors` is attached to Release **`v1-r5-mathphys-sft`**.
- `adapter_config.json` and `merge_lora.py` are in this repository root.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
adapter_dir = "<path/to/dir_containing_adapter_config_and_safetensors>"
tok = AutoTokenizer.from_pretrained(base, trust_remote_code=False)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="bfloat16", device_map="auto")
model = PeftModel.from_pretrained(model, adapter_dir)
# Optional merge:
# model = model.merge_and_unload()
```

Contact: GitHub @bo117 (bg201306132513@qq.com)
