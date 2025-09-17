
import numpy as np
from collections import Counter

class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def fit(self, X, y):
        self.tree = self._build_tree(X, y)
        
    def _best_split(self, X, y):
        m, n = X.shape
        if m <= 1:
            return None, None

        parent_entropy = self._entropy(y)
        best_gain = 0
        best_idx, best_val = None, None

        for idx in range(n):
            values = np.unique(X[:, idx])
            for val in values:
                left_mask = X[:, idx] <= val
                right_mask = X[:, idx] > val
                if sum(left_mask) == 0 or sum(right_mask) == 0:
                    continue
                gain = self._information_gain(y, left_mask, right_mask, parent_entropy)
                if gain > best_gain:
                    best_gain, best_idx, best_val = gain, idx, val
        return best_idx, best_val

    def _information_gain(self, y, left_mask, right_mask, parent_entropy):
        n = len(y)
        n_left, n_right = sum(left_mask), sum(right_mask)
        if n_left == 0 or n_right == 0:
            return 0
        e_left = self._entropy(y[left_mask])
        e_right = self._entropy(y[right_mask])
        return parent_entropy - (n_left/n * e_left + n_right/n * e_right)

    def _entropy(self, y):
        counts = np.bincount(y)
        probabilities = counts / len(y)
        return -sum(p * np.log2(p) for p in probabilities if p > 0)

    def _build_tree(self, X, y, depth=0):
        if len(set(y)) == 1:
            return y[0]
        if self.max_depth is not None and depth >= self.max_depth:
            return Counter(y).most_common(1)[0][0]
        if len(y) < self.min_samples_split:
            return Counter(y).most_common(1)[0][0]

        idx, val = self._best_split(X, y)
        if idx is None:
            return Counter(y).most_common(1)[0][0]

        left_mask = X[:, idx] <= val
        right_mask = X[:, idx] > val
        left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        return (idx, val, left, right)

    def _predict_one(self, x, node):
        if not isinstance(node, tuple):
            return node
        idx, val, left, right = node
        if x[idx] <= val:
            return self._predict_one(x, left)
        else:
            return self._predict_one(x, right)

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])
