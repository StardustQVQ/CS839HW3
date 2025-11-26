import os
import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

# ---------------------------------------------------------------------------
# 1. Config
# ---------------------------------------------------------------------------

@dataclass
class RLVRConfig:
    model_name: str = "gpt2"  # base GPT-2 model
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    max_new_tokens: int = 64
    temperature: float = 1.0
    top_k: int | None = 50  # or None

    # RL / GRPO stuff
    group_size: int = 4        # K completions per prompt
    batch_prompts: int = 4     # number of prompts per gradient step
    train_steps: int = 200     
    lr: float = 1e-5
    grad_clip: float = 1.0

    # verifier
    R_max: int = 20

    # logging / output
    out_dir: str = "gpt2_rlvr"

config = RLVRConfig()

os.makedirs(config.out_dir, exist_ok=True)

# ---------------------------------------------------------------------------
# 2. Load GPT-2 + tokenizer
# ---------------------------------------------------------------------------

print(f"Loading model {config.model_name} ...")
tokenizer = AutoTokenizer.from_pretrained(config.model_name)
model = AutoModelForCausalLM.from_pretrained(config.model_name)

# GPT-2 has no pad token by default; we usually set pad_token = eos_token
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

model.to(config.device)
model.train()  # we will be training

# ---------------------------------------------------------------------------
# 3. Verifier function v(y)
#    (example: count 's' or 'S' characters in the completion, capped at R_max)
# ---------------------------------------------------------------------------

R_MAX = config.R_max

def verifier_score(text: str) -> float:
    """
    Simple example: reward = # of 's' or 'S' in text, capped at R_MAX.
    """
    count_s = sum(ch in ("s", "S") for ch in text)
    return float(min(count_s, R_MAX))

# ---------------------------------------------------------------------------
# 4. Prompts
#    (load from prompts.txt if available; otherwise use a fallback list)
# ---------------------------------------------------------------------------

def load_prompts() -> List[str]:
    txt_path = "prompts.txt"
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines()]
        # keep non-empty lines
        prompts = [p for p in lines if p]
        if prompts:
            print(f"Loaded {len(prompts)} prompts from {txt_path}")
            return prompts

    # fallback prompts
PROMPTS = load_prompts()

# ---------------------------------------------------------------------------
# 5. Utilities: sampling completions and computing logprobs
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_completion(prompt: str) -> Tuple[str, str, torch.Tensor, int]:
    """
    Sample one completion from GPT-2 for a given prompt.

    Returns:
        full_text: prompt + completion (str)
        completion_text: completion only (str)
        full_ids: token ids tensor shape (1, T_total)
        prompt_len: number of tokens in the prompt
    """
    model.eval()

    # encode prompt
    prompt_ids = tokenizer.encode(prompt, return_tensors="pt").to(config.device)
    prompt_len = prompt_ids.size(1)

    # generate continuation
    out_ids = model.generate(
        prompt_ids,
        max_new_tokens=config.max_new_tokens,
        do_sample=True,
        temperature=config.temperature,
        top_k=config.top_k,
        pad_token_id=tokenizer.eos_token_id,
    )  # shape: (1, T_total)
    full_ids = out_ids
    full_text = tokenizer.decode(full_ids[0], skip_special_tokens=True)

    # decode completion only: the tokens after the prompt length
    completion_ids = full_ids[0, prompt_len:]
    completion_text = tokenizer.decode(completion_ids, skip_special_tokens=True)

    return full_text, completion_text, full_ids, prompt_len

def logprob_of_completion(
    full_ids: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:
    """
    Compute log pi_theta(completion | prompt) as a scalar tensor, given:
      - full_ids: token ids of [prompt + completion], shape (1, T_total)
      - prompt_len: number of tokens in prompt
    """
    model.train()  # enable gradient

    full_ids = full_ids.to(config.device)         # (1, T_total)
    T_total = full_ids.size(1)

    # Sanity check: we should have at least one completion token
    if T_total <= prompt_len:
        # no completion tokens were generated; return zero logprob
        # (or a very small value if you prefer)
        return torch.tensor(0.0, device=config.device, requires_grad=True)

    # Inputs to the model are all tokens except the last one.
    # The model predicts the next token at each position.
    inputs = full_ids[:, :-1]                     # (1, T_total-1)

    outputs = model(inputs, labels=None)
    logits = outputs.logits                       # (1, T_total-1, vocab_size)
    logprobs = F.log_softmax(logits, dim=-1)      # (1, T_total-1, vocab_size)

    # We want the log-probs for the COMPLETION tokens only.
    #
    # Token indices:
    #   full_ids:           [ 0, 1, 2, ..., prompt_len-1,  prompt_len, ..., T_total-1 ]
    #   prompt tokens:      indices 0 .. prompt_len-1
    #   completion tokens:  indices prompt_len .. T_total-1
    #
    # For a token at index j (1 <= j <= T_total-1),
    # its logprob is at logprobs[:, j-1, :].
    #
    # So completion tokens j = prompt_len .. T_total-1
    # correspond to logprobs positions i = j-1 = prompt_len-1 .. T_total-2.

    # Target ids for completion tokens:
    completion_target_ids = full_ids[:, prompt_len:]        # (1, T_comp)
    # Logprobs at positions that predict those completion tokens:
    completion_logprobs = logprobs[:, prompt_len-1:, :]     # (1, T_comp, vocab_size)

    # Now the time dimensions match:
    # completion_target_ids: (1, T_comp)
    # completion_logprobs:   (1, T_comp, vocab_size)

    completion_logprobs = completion_logprobs.gather(
        2, completion_target_ids.unsqueeze(-1)
    ).squeeze(-1)  # (1, T_comp)

    # Sum log-probs over all completion tokens
    logprob = completion_logprobs.sum(dim=1)      # (1,)
    return logprob.squeeze(0)                     # scalar tensor


# ---------------------------------------------------------------------------
# 6. Baseline evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_mean_reward(num_prompts: int = 20, samples_per_prompt: int = 1) -> float:
    model.eval()
    all_rewards = []
    prompts_subset = random.sample(PROMPTS, min(num_prompts, len(PROMPTS)))
    for p in prompts_subset:
        for _ in range(samples_per_prompt):
            _, comp, _, _ = sample_completion(p)
            r = verifier_score(comp)
            all_rewards.append(r)
    return float(sum(all_rewards) / len(all_rewards)) if all_rewards else 0.0

@torch.no_grad()
def show_example_completions(n: int = 5):
    model.eval()
    print("=== Example completions ===")
    for _ in range(n):
        p = random.choice(PROMPTS)
        full_text, comp, _, _ = sample_completion(p)
        r = verifier_score(comp)
        print("\nPrompt:")
        print(p)
        print("Completion:")
        print(comp)
        print(f"Verifier score: {r}")

# ---------------------------------------------------------------------------
# 7. GRPO training loop
# ---------------------------------------------------------------------------

def train_grpo():
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)

    print("Baseline mean verifier reward (before RL):")
    base_mean = evaluate_mean_reward(num_prompts=20, samples_per_prompt=2)
    print(f"  mean reward = {base_mean:.3f}")
    show_example_completions(n=3)

    reward_history: List[float] = []

    for step in range(config.train_steps):
        model.train()
        optimizer.zero_grad()

        num_prompts_available = len(PROMPTS)
        if num_prompts_available == 0:
            raise RuntimeError("PROMPTS list is empty. Please add some prompts.")

        batch_size = min(config.batch_prompts, num_prompts_available)
        batch_prompts = random.sample(PROMPTS, batch_size)
        batch_losses = []
        batch_rewards = []

        for prompt in batch_prompts:
            group_logprobs = []
            group_rewards = []

            # Sample K completions for this prompt
            for _ in range(config.group_size):
                full_text, completion_text, full_ids, prompt_len = sample_completion(prompt)
                r = verifier_score(completion_text)
                lp = logprob_of_completion(full_ids, prompt_len)

                group_rewards.append(r)
                group_logprobs.append(lp)

            # Convert to tensors
            group_logprobs = torch.stack(group_logprobs, dim=0)  # (K,)
            group_rewards_t = torch.tensor(
                group_rewards, device=config.device, dtype=torch.float32
            )  # (K,)

            # Group baseline + advantages
            mean_r = group_rewards_t.mean()
            advantages = group_rewards_t - mean_r

            # GRPO loss for this prompt group: - E[ A * log pi ]
            group_loss = -(advantages.detach() * group_logprobs).mean()
            batch_losses.append(group_loss)

            # Bookkeeping
            batch_rewards.extend(group_rewards)

        # Combine losses across prompts in the batch
        loss = torch.stack(batch_losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        batch_mean_reward = sum(batch_rewards) / max(len(batch_rewards), 1)
        reward_history.append(batch_mean_reward)

        if (step + 1) % 10 == 0:
            print(
                f"Step {step+1}/{config.train_steps} | "
                f"loss {loss.item():.4f} | "
                f"batch mean reward {batch_mean_reward:.3f}"
            )

    print("Finished GRPO training.")
    if len(reward_history) >= 10:
        print("Mean batch reward during training (last 10 steps):",
              sum(reward_history[-10:]) / 10)

    # Save a simple reward curve
    try:
        import matplotlib.pyplot as plt

        steps = list(range(1, len(reward_history) + 1))
        plt.figure()
        plt.plot(steps, reward_history)
        plt.xlabel("Training step")
        plt.ylabel("Mean reward in batch")
        plt.title("GRPO training: mean verifier reward vs step (GPT-2)")
        plt.grid(True)
        plot_path = os.path.join(config.out_dir, "reward_curve_gpt2.png")
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close()
        print(f"Saved reward curve to {plot_path}")
    except Exception as e:
        print("Could not plot reward curve (matplotlib missing or error):", e)

    # Final evaluation
    final_mean = evaluate_mean_reward(num_prompts=20, samples_per_prompt=2)
    print(f"Final mean verifier reward (after RL): {final_mean:.3f}")

    print("\n=== Example completions AFTER GRPO ===")
    show_example_completions(n=3)

    # Save trained model
    save_path = os.path.join(config.out_dir, "gpt2_rlvr_grpo")
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Saved fine-tuned model + tokenizer to {save_path}")

if __name__ == "__main__":
    train_grpo()
