"""Replay stores only transitions. Rich metadata goes to a separate research journal."""
import numpy as np


class Replay:
    def __init__(self):
        self.x, self.a, self.y, self.ids = [], [], [], []

    def add(self, x, a, y, experience_id):
        self.x.append(x.copy())
        self.a.append(a)
        self.y.append(y.copy())
        self.ids.append(experience_id)

    def __len__(self):
        return len(self.ids)

    def batch(self, indices):
        return (np.stack([self.x[i] for i in indices]),
                np.asarray([self.a[i] for i in indices]),
                np.stack([self.y[i] for i in indices]))

