# text_encoder.py

from sentence_transformers import SentenceTransformer
import numpy as np

class TextEncoder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def encode(self, text):
        """
        text: string
        returns: numpy vector (384,)
        """
        embedding = self.model.encode(text, normalize_embeddings=True)
        return embedding
