# reward_model_def.py

import torch.nn as nn

class RewardModel(nn.Module):
    """
    Simple reward model:
      - Embeds tokens
      - Averages embeddings
      - Passes through an MLP to produce a scalar reward.
    """
    def __init__(self, vocab_size, emb_dim=128, hidden=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x):
        """
        x: LongTensor of shape (B, T)
        returns: FloatTensor of shape (B,) with scalar reward predictions
        """
        emb = self.embed(x)          # (B, T, D)
        h = emb.mean(dim=1)          # (B, D) simple bag-of-tokens
        out = self.mlp(h)            # (B, 1)
        return out.squeeze(-1)       # (B,)
