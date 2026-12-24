# John Adel Wahba Meshreky — K-Means

K-Means code is in [`src/pipeline.py`](src/pipeline.py):

- Lines 142–166: prepare the text, genre, and numeric features. Text and genre stay separate so their weights can be adjusted.
- Lines 336–345: use three-fold GridSearchCV to choose k (4, 6, 8, 10, 12, or 15) and the genre weight (1.0 to 3.0).
- Lines 287–289: create K-Means with the selected k and pass its CV score into the model comparison.
- Lines 296–303: fit the tuned models and record their clustering metrics.

## Robert Romany Ayad Gad — Final Winning Model & Pipeline Execution

Final winning model and pipeline code are in [`src/pipeline.py`](src/pipeline.py):

- **Lines 347–354:** Select and configure the final winning clustering model.
- **Lines 198–215:** Extract and format cluster details and summaries.
- **Lines 319–335:** Persist and save clustering outputs and results.
- **Lines 363–382, 385–398:** Run and orchestrate the end-to-end pipeline execution.

## Ziad Mohamed Fekry — Agglomerative Clustering

Agglomerative Clustering code is in [`src/pipeline.py`](src/pipeline.py):

- Line 283: define the Agglomerative model and its parameter grid: number of clusters (4, 6, 8, 10, 12, 15) and linkage (ward, average, complete).
- Lines 290–294: use three-fold GridSearchCV to choose the best parameters.
- Lines 260–269: score each candidate with the Silhouette score, penalizing noise points.
- Lines 296–303: fit the tuned models and record their clustering metrics.
- Lines 218–230: calculate Silhouette, Davies-Bouldin, and Calinski-Harabasz scores.
- Lines 305–308: select the best eligible model by Silhouette score.

## Serag Elden Mohamed Samir — DBSCAN & Data Cleaning

My contributions to the project are in [`src/pipeline.py`](src/pipeline.py):

- **Lines 26–67:** Parse movie metadata, keywords, cast, and director information from the dataset.
- **Lines 70–139:** Clean and prepare movie data by removing duplicates, handling missing values, filtering invalid records, processing runtime and release year, and handling outliers.
- **Line 280:** Configure DBSCAN with different `eps` values (0.6, 0.7, 0.8) and `min_samples` values (5, 10, 20).
- **Lines 260–269:** Implement the Silhouette scoring function for clustering models, handling noise points produced by DBSCAN.
- 
## Abdelrahman Mamdouh Abdel Fattah — Gaussian Mixture & Feature Preparation

Feature preparation and Gaussian Mixture code is in src/pipeline.py:

- Lines 142-166: build the text, genre and numeric features: TF-IDF over the film overview, SVD down to 25 dimensions, genres as a multi-label block with inverse-frequency weights, and year/runtime scaled and down-weighted (×0.12).
- Lines 233-250: GenreBlockWeight, the transformer that lets the genre weight be tuned inside the grid search.
- Lines 281-282: define the Gaussian Mixture model and its parameter grid (n_components, covariance_type, reg_covar, n_init).
