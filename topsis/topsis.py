"""
TOPSIS: Technique for Order of Preference by Similarity to Ideal Solution
(Hwang & Yoon, 1981).

For alternatives i and criteria j with values x_ij:
  1. vector-normalise each criterion: r_ij = x_ij / sqrt(sum_i x_ij^2)
  2. weight:                          v_ij = w_j r_ij
  3. ideal A+ and anti-ideal A-: best and worst v_ij per criterion
     (max for a benefit criterion, min for a cost criterion)
  4. distances S+_i, S-_i to A+ and A- (Euclidean)
  5. closeness C_i = S-_i / (S+_i + S-_i), in [0, 1]; rank by C_i descending

Entropy weights (objective): p_ij = x_ij / sum_i x_ij,
E_j = -sum_i p_ij ln p_ij / ln m, w_j proportional to 1 - E_j.
"""
import numpy as np


def topsis(X, weights, benefit):
    X = np.asarray(X, float)
    w = np.asarray(weights, float)
    w = w / w.sum()
    norm = np.sqrt((X ** 2).sum(0))
    V = X / np.where(norm == 0, 1, norm) * w
    best = np.where(benefit, V.max(0), V.min(0))
    worst = np.where(benefit, V.min(0), V.max(0))
    s_plus = np.sqrt(((V - best) ** 2).sum(1))
    s_minus = np.sqrt(((V - worst) ** 2).sum(1))
    c = s_minus / np.where(s_plus + s_minus == 0, 1, s_plus + s_minus)
    rank = (-c).argsort().argsort() + 1
    return c, rank


def entropy_weights(X):
    X = np.asarray(X, float)
    m = X.shape[0]
    P = X / X.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        E = -np.nansum(np.where(P > 0, P * np.log(P), 0), 0) / np.log(m)
    d = 1 - E
    return d / d.sum()


if __name__ == "__main__":
    # sanity check: a dominating alternative must rank first, a dominated one last
    X = [[1.0, 10.0], [2.0, 5.0], [3.0, 1.0]]          # criterion 0 cost, criterion 1 benefit
    c, r = topsis(X, [1, 1], [False, True])
    assert r[0] == 1 and r[2] == 3, (c, r)
    print("closeness", np.round(c, 3), "rank", r)
