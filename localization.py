# localization.py

import numpy as np

def smooth_scores(scores, window_size=3):
    """
    Simple moving average smoothing.
    """
    if len(scores) < window_size:
        return scores

    smoothed = np.convolve(
        scores,
        np.ones(window_size) / window_size,
        mode="same"
    )
    return smoothed


def find_best_window(scores, threshold=0.2):
    """
    Finds the longest continuous region above threshold.
    Returns (start_index, end_index).
    """
    best_start = None
    best_end = None
    best_len = 0

    current_start = None

    for i, score in enumerate(scores):
        if score >= threshold:
            if current_start is None:
                current_start = i
        else:
            if current_start is not None:
                length = i - current_start
                if length > best_len:
                    best_len = length
                    best_start = current_start
                    best_end = i - 1
                current_start = None

    # Handle case where region goes till end
    if current_start is not None:
        length = len(scores) - current_start
        if length > best_len:
            best_start = current_start
            best_end = len(scores) - 1

    return best_start, best_end
