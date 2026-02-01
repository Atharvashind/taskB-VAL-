from data.dataset import TaskBDataset
from video_loader import VideoLoader
from image_encoder import ImageEncoder
from text_encoder import TextEncoder
from similarity import cosine_similarity
from localization import smooth_scores, find_best_window
import numpy as np


def main():
    train_path = "data/train.json"
    val_path = "data/val.json"

    train_dataset = TaskBDataset(train_path)
    val_dataset = TaskBDataset(val_path)

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))

    sample = train_dataset[0]
    print(sample)

    video_loader = VideoLoader()
    video_path = video_loader.download_video(sample["video_link"])

    duration = video_loader.get_video_duration(video_path)
    segments = video_loader.segment_video(duration, segment_length=5)

    print("Video path:", video_path)
    print("Duration:", duration)
    print("First 5 segments:", segments[:5])

    encoder = ImageEncoder(device="cpu")
    text_encoder = TextEncoder()

    question_vec = text_encoder.encode(sample["question"])

    segment_scores = []

    for (start_sec, end_sec) in segments:
        frames = video_loader.extract_frames_for_segment(
            video_path,
            start_sec,
            end_sec,
            num_frames=3
        )

        segment_vec = encoder.encode_frames(frames)
        score = cosine_similarity(question_vec, segment_vec)
        segment_scores.append(score)

    print("Raw similarity scores (first 10):")
    print(segment_scores[:10])

    smoothed_scores = smooth_scores(segment_scores, window_size=3)

    print("Smoothed scores (first 10):")
    print(smoothed_scores[:10])

    # 🔑 adaptive threshold (much safer)
    threshold = float(np.mean(smoothed_scores))

    start_idx, end_idx = find_best_window(
        smoothed_scores,
        threshold=threshold
    )

    if start_idx is not None:
        pred_start_sec = segments[start_idx][0]
        pred_end_sec = segments[end_idx][1]

        print("\nPREDICTED ANSWER WINDOW")
        print("Start second:", pred_start_sec)
        print("End second  :", pred_end_sec)
    else:
        print("No answer window detected.")

    print("\nGROUND TRUTH WINDOW")
    print("GT Start second:", sample["answer_start"])
    print("GT End second  :", sample["answer_end"])


if __name__ == "__main__":
    main()
