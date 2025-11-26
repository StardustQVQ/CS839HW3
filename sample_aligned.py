from transformers import AutoTokenizer, AutoModelForCausalLM
from heuristic import compute_reward
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"

model_dir = "gpt2_aligned"   # <--- your folder

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(model_dir).to(device)

prompt = "The secret of universe"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

output_ids = model.generate(
    inputs["input_ids"],
    max_new_tokens=80,
    do_sample=True,
    temperature=0.8,
    top_k=40,
)

out = tokenizer.decode(output_ids[0], skip_special_tokens=True)
out_r = compute_reward(out)
print(out)
print("reward: ",out_r)