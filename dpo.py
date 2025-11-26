# rlhf_dpo.py

import random
import torch
import torch.nn.functional as F
import torch.optim as optim

from heuristic import compute_reward
from reward_model import RewardModel

# TODO: adapt these imports to your own nanoGPT code
# For example, if you have a GPT model class and a function to load it:
#from model import GPT  # or however your model is defined
from reward_data import encode, decode  # must match train_reward_model.py
from transformers import AutoTokenizer, AutoModelForCausalLM

# You might have some config file that defines vocab_size, etc.
vocab_size = 65

# ===== GPT-2 utilities ==============================================

def load_gpt2_models(model_name="gpt2", device="cpu"):
    """
    Load GPT-2 tokenizer and two copies of GPT-2 model:
    - ref_model: frozen reference
    - policy_model: trainable policy (initialized from same weights)
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # ensure we have a pad token (GPT-2 normally doesn't)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_model = AutoModelForCausalLM.from_pretrained(model_name)
    policy_model = AutoModelForCausalLM.from_pretrained(model_name)

    ref_model.to(device)
    policy_model.to(device)

    ref_model.eval()        # frozen
    policy_model.train()    # we will update this one

    return tokenizer, ref_model, policy_model


def sample_completion(model, tokenizer, prompt: str,
                      max_new_tokens=50, temperature=1.0, device="cpu"):
    """
    Sample a completion from GPT-2 given a prompt using model.generate.
    Returns the *full* generated text (prompt + completion).
    """
    model.eval()
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False
    ).to(device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id
        )

    # decode the whole sequence (prompt + completion)
    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return full_text


def get_logprob_of_completion_policy(model, tokenizer,
                                     prompt: str, completion: str,
                                     device: str):
    model.eval()  # but DO NOT use torch.no_grad() here

    # tokenize prompt and full text
    prompt_enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    full_text = prompt + completion
    full_enc = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)

    input_ids = full_enc["input_ids"].to(device)       # (1, T)
    attention_mask = full_enc["attention_mask"].to(device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits                            # (1, T, vocab)
    log_probs = F.log_softmax(logits, dim=-1)

    target_ids = input_ids[:, 1:]                      # (1, T-1)
    log_probs = log_probs[:, :-1, :]

    token_logprobs = log_probs.gather(
        2, target_ids.unsqueeze(-1)
    ).squeeze(-1)                                      # (1, T-1)

    prompt_len = prompt_enc["input_ids"].shape[1]
    completion_logprob = token_logprobs[0, prompt_len-1:].sum()
    return completion_logprob

def get_logprob_of_completion_ref(model, tokenizer,
                                  prompt: str, completion: str,
                                  device: str):
    model.eval()
    prompt_enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    full_text = prompt + completion
    full_enc = tokenizer(full_text, return_tensors="pt", add_special_tokens=False)

    input_ids = full_enc["input_ids"].to(device)       # (1, T)
    attention_mask = full_enc["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        log_probs = F.log_softmax(logits, dim=-1)

        target_ids = input_ids[:, 1:]
        log_probs = log_probs[:, :-1, :]
        token_logprobs = log_probs.gather(
            2, target_ids.unsqueeze(-1)
        ).squeeze(-1)                                  # (1, T-1)

        prompt_len = prompt_enc["input_ids"].shape[1]
        completion_logprob = token_logprobs[0, prompt_len-1:].sum()

    return completion_logprob



# ===== Preference selection =========================================

def choose_preferred(completion1: str, completion2: str):
    """
    Decide which completion is preferred based on the heuristic reward.
    Returns (y_pos, y_neg).
    """
    r1 = compute_reward(completion1)
    r2 = compute_reward(completion2)

    if r1 >= r2:
        return completion1, completion2
    else:
        return completion2, completion1


# ===== Main DPO training loop =======================================

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load GPT-2 models
    tokenizer, ref_model, policy = load_gpt2_models(
        model_name="gpt2",  # you can use "gpt2-medium" etc. if you want
        device=device
    )

    # 2. Load prompts (one per line)
    #    e.g. file 'prompts.txt' in same directory
    prompts = []
    with open("prompts.txt", "r", encoding="utf-8") as f:
        prompts_line = f.readlines()
        for line in prompts_line:
            line = line.strip()
            if line:
                prompts.append(line)

    if not prompts:
        raise RuntimeError("No prompts found in prompts.txt")

    # DPO hyperparameters
    beta = 1.0
    lr = 1e-5
    batch_size = 4
    steps = 200   # adjust depending on compute

    optimizer = optim.Adam(policy.parameters(), lr=lr)

    def dpo_batch_step(batch_prompts):
        pos_logps = []
        neg_logps = []
        pos_logps_ref = []
        neg_logps_ref = []

        for p in batch_prompts:
            # sample two completions from current policy
            y1 = sample_completion(policy, tokenizer, p,
                                   max_new_tokens=50,
                                   temperature=1.0,
                                   device=device)
            y2 = sample_completion(policy, tokenizer, p,
                                   max_new_tokens=50,
                                   temperature=1.0,
                                   device=device)

            # For simplicity, we treat the "completion" as the part after the prompt.
            # We'll recover completions by removing the prompt prefix if present.
            # Note: depending on how GPT-2 behaves, you might want to refine this.
            if y1.startswith(p):
                c1 = y1[len(p):]
            else:
                c1 = y1
            if y2.startswith(p):
                c2 = y2[len(p):]
            else:
                c2 = y2

            # select preferred and non-preferred completions by heuristic
            y_pos_completion, y_neg_completion = choose_preferred(c1, c2)

            # reconstruct full texts for log-prob calculation
            y_pos_full = p + y_pos_completion
            y_neg_full = p + y_neg_completion

            # log probs under current policy and reference model
            lp_pos = get_logprob_of_completion_policy(policy, tokenizer, p, y_pos_completion, device)
            lp_neg = get_logprob_of_completion_policy(policy, tokenizer, p, y_neg_completion, device)

            lp_pos_ref = get_logprob_of_completion_ref(ref_model, tokenizer, p, y_pos_completion, device)
            lp_neg_ref = get_logprob_of_completion_ref(ref_model, tokenizer, p, y_neg_completion, device)

            pos_logps.append(lp_pos)
            neg_logps.append(lp_neg)
            pos_logps_ref.append(lp_pos_ref)
            neg_logps_ref.append(lp_neg_ref)

        pos_logps = torch.stack(pos_logps)         # (B,)
        neg_logps = torch.stack(neg_logps)
        pos_logps_ref = torch.stack(pos_logps_ref)
        neg_logps_ref = torch.stack(neg_logps_ref)

        # DPO loss:
        # Δ = (log πθ(y+|x) − log πθ(y−|x)) − (log πref(y+|x) − log πref(y−|x))
        delta_pi = (pos_logps - neg_logps) - (pos_logps_ref - neg_logps_ref)
        loss = -torch.mean(torch.log(torch.sigmoid(beta * delta_pi)))
        return loss

    # 3. Training loop
    for step in range(steps):
        batch_prompts = random.sample(prompts, k=min(batch_size, len(prompts)))
        loss = dpo_batch_step(batch_prompts)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 20 == 0:
            print(f"Step {step}/{steps}, DPO loss = {loss.item():.4f}")

    # 4. Save aligned GPT-2 policy model
    policy.save_pretrained("gpt2_aligned_dpo.pt")
    tokenizer.save_pretrained("gpt2_aligned_dpo.pt")
    print("Saved aligned GPT-2 policy to ./gpt2_aligned_dpo")


if __name__ == "__main__":
    main()