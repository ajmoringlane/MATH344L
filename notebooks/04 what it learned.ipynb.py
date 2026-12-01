# Written by Anthony Joseph Moringlane

# Part A: Setup -AM

import os
import sys
import numpy as np
import pandas as pd

if not os.path.exists("MATH344L"):
    !git clone https://github.com/ajmoringlane/MATH344L.git

sys.path.insert(0, "MATH344L/src")

from evaluate import to_matrix
from models import baseline_matrix, rank_k

if not os.path.exists("ml-100k"):
    !wget -q https://files.grouplens.org/datasets/movielens/ml-100k.zip
    !unzip -q ml-100k.zip

ratings = pd.read_csv("ml-100k/u.data", sep="\t",
                      names=["user", "item", "rating", "time"])

titles = pd.read_csv("ml-100k/u.item", sep="|", encoding="latin-1",
                     header=None, usecols=[1])[1].to_numpy()

print(len(titles), titles[49])


# Part B: Model 2 -AM

R = to_matrix(ratings)
known = ~np.isnan(R)
B = baseline_matrix(R)
X = np.where(known, R - B, 0.0)
U, s, Vt = np.linalg.svd(X, full_matrices=False)

n_ratings = known.sum(axis=0)
popular = n_ratings >= 50
print("popular movies:", popular.sum())


# Part C: hidden factors -AM

def show_factor(f, n=6):
    v = Vt[f - 1]
    idx = np.where(popular)[0]
    order = idx[np.argsort(v[idx])]

    print(f"Factor {f}, one end:")
    for m in order[:n]:
        print(f" {v[m]:+.3f} {titles[m]}")

    print(f"Factor {f}, other end:")
    for m in order[::-1][:n]:
        print(f" {v[m]:+.3f} {titles[m]}")

show_factor(1)
show_factor(3)


# Exercise 1 -AM

show_factor(2)

# Factor 1: Dark films vs crowd pleasers
# Factor 2: TBD
# Factor 3: Sci-fi/action vs family films

# Some factors are harder to name because SVD
# finds rating patterns instead of movie genres.
