# dataset.py

import json

class TaskBDataset:
    def __init__(self,json_path):
        """
        json_path: path to train.json / val.json / test.json
        """
        with open(json_path, "r") as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
     item = self.data[idx]

     sample = {
        "sample_id": item.get("sample_id", idx),
        "question": item["question"],
        "video_link": item.get("video_url") or item.get("video_link"),
        "answer_start": item.get("answer_start_second"),
        "answer_end": item.get("answer_end_second"),
       }

     return sample

