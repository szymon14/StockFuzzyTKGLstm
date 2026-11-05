"""Ocena sentymentu nagłówków modelem FinBERT (ProsusAI/finbert).

score = P(positive) - P(negative), w zakresie [-1, 1].
Wymaga: pip install transformers
"""
import numpy as np


class FinbertScorer:
    def __init__(self, model_name="ProsusAI/finbert", device=None, batch_size=32):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as e:
            raise ImportError("Sentyment wymaga pakietu transformers: pip install transformers") from e
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.pos_idx, self.neg_idx = labels["positive"], labels["negative"]
        self.batch_size = batch_size

    def score(self, texts):
        scores = []
        for i in range(0, len(texts), self.batch_size):
            batch = [str(t) for t in texts[i:i + self.batch_size]]
            enc = self.tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                probs = self.torch.softmax(self.model(**enc).logits, dim=-1).cpu().numpy()
            scores.append(probs[:, self.pos_idx] - probs[:, self.neg_idx])
        return np.concatenate(scores) if scores else np.array([])
