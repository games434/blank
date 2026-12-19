# training_sources에 넣은 코드 파일 예시
def tokenize_korean(text: str) -> list[str]:
    """공백 기준으로 간단히 토큰을 나눈다."""
    return [tok.strip() for tok in text.split() if tok.strip()]


def cosine_lr(step: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    import math
    if max_steps <= 1:
        return min_lr
    ratio = min(1.0, max(0.0, step / max_steps))
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)
