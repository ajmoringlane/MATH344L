# Predicting Movie Ratings with Low-Rank Matrices

![Test error of every model we built](figures/hero.png)

**Our best model predicts hidden movie ratings to within 0.930 stars (RMSE), 3.2% better than the best simple average (0.961), and without being told any genres it discovered a "sci-fi vs. musicals and family films" taste factor.**

## The question
Can you predict what someone will like from what everyone else likes? We wanted to see how far plain linear algebra gets on real ratings, and whether it actually beats simply averaging, which is much easier to do.

## The idea
Put the ratings in a matrix: one row per user, one column per movie. 94% of it is empty. If tastes depend on a few hidden factors, the full matrix should be close to low rank. We predict the baseline (average + user effect + movie effect), then let the SVD fill in the personal part with its best rank-k approximation. We hid 10% of the ratings as a test set and never used them to build any model.

## Results
1. **Low rank beats averages, but only with the baseline subtracted.** Taking the SVD after filling the gaps with movie averages never beats the baseline (best 0.975 vs. 0.961), but subtracting the baseline first gets 0.933 at k = 10, and refilling the gaps iteratively gets 0.930 at k = 2.

   ![Test error against k](figures/rmse_vs_k.png)

2. **What it learned.** Without being told any genres, the SVD discovered a "sci-fi vs. musicals and family films" factor; from just 11 of our ratings it moved Pulp Fiction up 0.26 stars and The English Patient down 0.27 stars, although 9 of its top 10 picks were the same crowd favorites the simple average recommends.

## Limitations
- With only about 10 ratings, a new user mostly gets the same crowd favorites as everyone else (9 of our top 10 matched the baseline). The personal part of a prediction is only a few tenths of a star.
- It can't recommend a movie nobody has rated yet, and a user with no ratings gets the same list as everyone.
- The 3% improvement is real (it held on a second random split) but small: one star of error is still a lot.
- The data is from 1998, so it only knows older movies.

## How to run it
Open any notebook in `notebooks/`, click "Open in Colab", then Runtime -> Run all. Each notebook downloads the data itself. Our functions are in `src/evaluate.py` and `src/models.py`.

| Notebook | What it shows |
|---|---|
| `01_ratings_matrix.ipynb` | The ratings as a 943 x 1682 matrix that is 93.7% empty |
| `02_baselines.ipynb` | The honest train/test split and the average-based baselines |
| `03_low_rank.ipynb` | SVD predictions against k, and the three low-rank models |
| `04_what_it_learned.ipynb` | The hidden factors, and recommendations for us as a new user |
| `05_hero_figure.ipynb` | The figure at the top of this page |

## Data and references
- MovieLens 100K, GroupLens Research (https://grouplens.org/datasets/movielens/100k/). Not included here, as required by its license.
- F. M. Harper and J. A. Konstan (2015), The MovieLens Datasets: History and Context, ACM TiiS 5(4).
- C. Eckart and G. Young (1936), The approximation of one matrix by another of lower rank, Psychometrika 1, 211-218.

## Use of AI tools
AI Tools were used to clear up issues with python. | Also used to test our work to ensure it was correct

## About
Anthony Moringlane and Tyler Zolkos, MATH 344L, University of South Carolina, Fall 2026.

### Who did what
- **Milestone 1:** Anthony: Parts A-B, Exercises 1-4. Tyler: Parts C-D, Section 6, Exercises 5-8.
- **Milestone 2:** Anthony: Parts A-C, Exercises 1-2. Tyler: Parts D-F, Exercise 1 (verification), Exercise 3.
- **Milestone 3:** Anthony: Sections 1-4, Exercises 1-3. Tyler: Sections 5-7, Exercises 4-6.
- **Milestone 4:** Anthony: Sections 1-4, Exercise 1. Tyler: Section 5, Exercises 2-4.
