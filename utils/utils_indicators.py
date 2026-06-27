from collections import deque

import numpy as np


def calculate_rsi(buffer: deque) -> float:
    prices = np.asarray(buffer)
    diffs = np.diff(prices)

    gains = np.maximum(diffs, 0.0)
    losses = np.maximum(-diffs, 0.0)

    avg_gain = gains.mean()
    avg_loss = losses.mean()

    if avg_loss == 0.0:
        return 100.0

    rs = avg_gain / avg_loss

    return 100 - (100 / (1 + rs))


def calculate_bb(
    buffer: deque, zscore_upper: float, zscore_lower: float
) -> tuple[float, float, float]:
    prices = np.asarray(buffer)
    std = prices.std()

    middle_band = prices.mean()
    upper_band = middle_band + zscore_upper * std
    lower_band = middle_band - zscore_lower * std

    return middle_band, upper_band, lower_band
