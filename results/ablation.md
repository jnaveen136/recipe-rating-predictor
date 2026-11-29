# Feature ablation: which features actually help?

Produced by `python -m src.ablation` (raw numbers in `results/ablation.csv`). Each row retrains the model with one feature group added or removed, using the same stratified 80/20 split (`random_state=42`) and preprocessing as `src/train.py`. "−" means that group was removed from the full pipeline.

| Features | LightGBM acc | LightGBM macro-F1 | LogReg acc | LogReg macro-F1 |
|---|---|---|---|---|
| **Full pipeline (all features)** | **0.7889** | **0.356** | **0.7841** | **0.356** |
| Text only (TF-IDF 1–2 grams) | 0.7801 | 0.293 | 0.7775 | 0.275 |
| No text (numeric + categorical only) | 0.7676 | 0.240 | 0.7683 | 0.246 |
| Raw columns only (no engineered features) | 0.7841 | 0.337 | 0.7823 | 0.336 |
| − text statistics (length, `!`, `?`) | 0.7848 | 0.324 | 0.7808 | 0.325 |
| − vote features (net votes, reputation × votes) | 0.7878 | 0.326 | 0.7845 | 0.348 |
| − time features | 0.7874 | 0.332 | 0.7848 | 0.369 |
| − bigrams (unigrams only) | 0.7907 | 0.350 | 0.7804 | 0.351 |

Reference: always predicting 5 → accuracy 0.761, macro-F1 0.144.

## Findings
1. **The review text carries most of the signal.** Adding TF-IDF to the numeric and categorical features raises macro-F1 from 0.24 to 0.36 in both models.
2. **The engineered features give a modest gain, mostly on the rare classes.** The full feature set beats raw columns only by about +0.02 macro-F1 (≈ 6% relative) and about +0.5 accuracy points.
3. **Text statistics are the most useful engineered group.** Removing them costs about 0.03 macro-F1 in both models. Question marks flag rating 0 (a comment with no rating), long rants flag low ratings, and exclamation marks flag 5-star reviews.
4. **Vote features help LightGBM** (−0.03 macro-F1 without them) but not Logistic Regression. Trees can combine net votes with other signals; a linear model gets little beyond the raw thumbs counts.
5. **Time features don't help.** Logistic Regression scores higher without them (0.369 vs 0.356). They're candidates for removal.
6. **Bigrams help the linear model** (+0.4 accuracy points; it needs "not good" as its own column), and they make no clear difference for LightGBM.

## Caveat: noise
The validation set has 2,728 reviews (one review = 0.04 accuracy points). The standard error of accuracy near 0.79 is ≈ ±0.8 points, so **accuracy differences under one point are not significant**. Macro-F1 is also noisy, because class 2 has only 35 validation examples. To settle the small effects, repeat this across several seeds or CV folds.

The larger improvements in this project came from elsewhere: removing harmful features (TF-IDF on `CommentID`, IDs treated as numbers) and stacking (macro-F1 0.384, accuracy 0.798).
