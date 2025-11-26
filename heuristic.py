# heuristic.py

def compute_reward(text: str) -> int:
    """
    Heuristic reward: count how many 'a' (case-insensitive) appear in the text.
    """
    text = text.lower()
    return text.count('a')

def verifier_score(text: str) -> float:
    count_s = sum(ch in ('s', 'S') for ch in text)
    return float(min(count_s, 20))
