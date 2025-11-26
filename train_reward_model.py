# train_reward_model.py

import torch
import torch.nn as nn
import torch.optim as optim

from reward_data import build_reward_dataset, build_reward_dataloader
from reward_model import RewardModel

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Build dataset + dataloader
    vocab_size, dataset = build_reward_dataset(
        path_to_text="./train.txt",  # adapt if needed
        max_lines=50000,           # to keep training fast
        max_len=64
    )
    print("vocab size =", vocab_size)
    print("dataset size =", len(dataset))

    loader = build_reward_dataloader(dataset, batch_size=64, shuffle=True)

    # 2. Define reward model
    rm = RewardModel(vocab_size=vocab_size, emb_dim=128, hidden=128).to(device)
    optimizer = optim.Adam(rm.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    # 3. Train
    epochs = 1000
    n = len(dataset)

    for epoch in range(epochs):
        rm.train()
        total_loss = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = rm(xb)    
            #print("label",yb,"pred",pred)
            loss = criterion(pred, yb)
            
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * xb.size(0)

        avg_loss = total_loss / n
        print("DEBUG loss:", total_loss)
        print(f"Epoch {epoch+1}/{epochs}: MSE = {avg_loss:.4f}")

    # 4. Save reward model
    torch.save(rm.state_dict(), "reward_model.pt")
    print("Saved reward model to reward_model.pt")


if __name__ == "__main__":
    main()
