# reward_data.py

import torch
from torch.utils.data import Dataset, DataLoader

class RewardDataset(Dataset):
    """
    Dataset of (token_ids, scalar_reward) pairs, where the reward is
    computed from the original text (e.g., count of 'a').
    """
    def __init__(self, data, max_len=128):
        """
        data: list of (token_ids: List[int], reward: float/int)
        """
        self.data = data
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids, r = self.data[idx]
        ids = ids[:self.max_len]
        x = torch.tensor(ids, dtype=torch.long)
        y = torch.tensor(r, dtype=torch.float32)
        return x, y
    

def encode(s,stoi):
    return [stoi[c] for c in s] # encoder: take a string, output a list of integers

def decode(l,itos):
    return ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

def collate_fn(batch):
    """
    Pads sequences in the batch to the same length.
    """
    xs, ys = zip(*batch)
    max_len = max(x.size(0) for x in xs)
    padded = []
    for x in xs:
        pad_len = max_len - x.size(0)
        if pad_len > 0:
            x = torch.cat([x, torch.zeros(pad_len, dtype=torch.long)], dim=0)
        padded.append(x)
    xs = torch.stack(padded, dim=0)
    ys = torch.stack(ys, dim=0)
    return xs, ys


def build_reward_dataset(path_to_text="train.txt",
                         max_lines=None,
                         max_len=128):
    """
    Reads text lines, computes heuristic rewards, encodes them, and builds
    a RewardDataset object.

    Returns: dataset (RewardDataset)
    """
    from heuristic import compute_reward  # local import to avoid cycles

    texts = []
    rewards = []
    stoi = []
    
    print("------DEBUG--------")
    with open(path_to_text, "r", encoding="utf-8") as f:
        data_char = f.read()
        data_line = data_char.splitlines()
        chars = sorted(list(set(data_char)))
        vocab_size = len(chars)

        stoi = { ch:i for i,ch in enumerate(chars) }
        #print(stoi)
        #itos = { i:ch for i,ch in enumerate(chars) }
        for line in data_line:
            #print("INSIDE LOOP")
            #if max_lines is not None and i >= max_lines:
            #    break
            line = line.strip()
            print(line)
            if not line:
                continue
            r = compute_reward(line)
            texts.append(line)
            rewards.append(r)
        

    data = []
    #print(texts)
    #print(rewards)
    for line, r in zip(texts, rewards):
        ids = encode(line,stoi)
        print("DEBUG ids",ids)
        if len(ids) == 0:
            continue
        data.append((ids, r))

    dataset = RewardDataset(data, max_len=max_len)
    return vocab_size, dataset


def build_reward_dataloader(dataset,
                            batch_size=64,
                            shuffle=True):
    """
    Wraps a RewardDataset into a DataLoader with the collate_fn.
    """
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn
    )
    return loader
