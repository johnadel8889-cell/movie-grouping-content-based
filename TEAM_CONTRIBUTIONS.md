# John Adel Wahba Meshreky — K-Means

K-Means code is in [`src/pipeline.py`](src/pipeline.py):

- Lines 142–166: prepare the text, genre, and numeric features. Text and genre stay separate so their weights can be adjusted.
- Lines 336–345: use three-fold GridSearchCV to choose k (4, 6, 8, 10, 12, or 15) and the genre weight (1.0 to 3.0).
- Lines 287–289: create K-Means with the selected k and pass its CV score into the model comparison.
- Lines 296–303: fit the tuned models and record their clustering metrics.
