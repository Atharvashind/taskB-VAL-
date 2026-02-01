# image_encoder.py
import torch
import torch.nn as nn
import numpy as np
import torchvision.transforms as T
from torchvision import models


class ImageEncoder:
    def __init__(self, device="cpu"):
        self.device = device
        
        # Load pretrained ResNet-18
        self.model = models.resnet18(pretrained=True)
        self.model.fc = nn.Identity()  # remove classification head
        self.model.to(self.device)
        self.model.eval()
        self.proj = nn.Linear(512, 384, bias=False)
        self.proj.to(self.device)
        self.proj.eval()

        # Image preprocessing
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def encode_frames(self, frames):
        """
        frames: list of numpy arrays (H, W, 3)
        returns: numpy vector (D,)
        """
        if len(frames) == 0:
            return None

        tensors = []
        for frame in frames:
            tensor = self.transform(frame).unsqueeze(0)
            tensors.append(tensor)

        batch = torch.cat(tensors).to(self.device)

        with torch.no_grad():
          features = self.model(batch)
          features = self.proj(features)

        # Average frame features → segment feature
        segment_feature = features.mean(dim=0)

        return segment_feature.cpu().numpy()


       

