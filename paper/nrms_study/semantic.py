"""Exploratory variant with frozen course-supplied embeddings and a learned projection."""
from torch import nn
import nrms


class SemanticNRMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout = nn.Dropout(.2)
        self.news = nn.Linear(384, 256, bias=False)
        self.user = nrms.AttentionPool(256)

    def encode(self, table, idx):
        return self.news(self.dropout(table[idx]))
