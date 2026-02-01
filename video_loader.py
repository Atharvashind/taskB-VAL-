# video_loader.py

import os
import subprocess
import cv2
import numpy as np

class VideoLoader:
    def __init__(self, video_dir="videos"):
        self.video_dir = video_dir
        os.makedirs(video_dir, exist_ok=True)

    def download_video(self, video_url):
        """
        Downloads YouTube video using yt-dlp.
        Returns local video path.
        """
        video_id = video_url.split("v=")[-1]
        output_path = os.path.join(self.video_dir, f"{video_id}.mp4")

        if not os.path.exists(output_path):
            print(f"Downloading video {video_id} with yt-dlp...")

            command = [
                "yt-dlp",
                "-t", "mp4",
                "-o", output_path,
                video_url
            ]

            subprocess.run(command, check=True)

        return output_path

    def get_video_duration(self, video_path):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        cap.release()

        return frame_count / fps

    def segment_video(self, duration, segment_length=5):
        segments = []
        start = 0.0

        while start < duration:
            end = min(start + segment_length, duration)
            segments.append((start, end))
            start = end

        return segments

    def extract_frames_for_segment(
        self,
        video_path,
        start_sec,
        end_sec,
        num_frames=3
    ):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)

        times = np.linspace(start_sec, end_sec, num_frames + 2)[1:-1]
        frames = []

        for t in times:
            frame_id = int(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            if ret:
                frames.append(frame)

        cap.release()
        return frames
