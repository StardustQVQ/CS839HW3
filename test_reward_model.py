import torch
from reward_model import RewardModel
from reward_data import encode
from heuristic import compute_reward

THRESHOLD = 20
IF_VERIFY = True 
device = "cuda" if torch.cuda.is_available() else "cpu"
vocab_size = 65
stoi = []
high_score = []
low_score = []
cnt = 0
cnt_l = 0

# 1. Load trained reward model
rm = RewardModel(vocab_size=vocab_size, emb_dim=128, hidden=128).to(device)
rm.load_state_dict(torch.load("reward_model.pt", map_location=device))
rm.eval()

with open("train.txt", "r", encoding="utf-8") as f:
        data = f.read()
        chars = sorted(list(set(data)))
        vocab_size = len(chars)
        stoi = { ch:i for i,ch in enumerate(chars) }
        #print(stoi)

def score_text(text: str):
    # true heuristic reward
    true_r = compute_reward(text)
    # encode and get model prediction
    ids = encode(text,stoi)
    x = torch.tensor(ids, dtype=torch.long, device=device)[None, ...]  # shape (1, T)
    with torch.no_grad():
        pred_r = rm(x).item()
    #print(f"Text: {repr(text)}")
    #print(f"  Heuristic reward (count 'a'): {true_r}")
    #print(f"  Reward model prediction    : {pred_r:.3f}")
    #print("-" * 60)
    return pred_r

with open("out.txt", "r", encoding="utf-8") as f:
    data = f.readlines()
    pr = 0
    
    for line in data:
        line = line.strip()
        #print("INSIDE LOOP")
        #print("DEBUG line", line)
        if not line:
            continue
        r = compute_reward(line)
        pr = score_text(line)
        #print("DEBUG score:",pr,"count", compute_reward(line))
        if(pr > 3 and cnt < THRESHOLD):
            cnt = cnt + 1
            high_score.append((line,pr))
        if(pr < 1 and cnt_l < THRESHOLD):
            cnt_l = cnt_l + 1
            low_score.append((line,pr))
            
print("--------lines with score greater than 3--------")
for line, score in high_score:
     print("text: ",line," ","score: ",score)

print("--------lines with score smaller than 1--------")
for line, score in low_score:
     print("text: ",line," ","score: ",score)