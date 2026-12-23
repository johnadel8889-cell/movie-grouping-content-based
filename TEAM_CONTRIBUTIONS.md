# Team Contributions

## John Adel Wahba Meshreky — K-Means

**Assigned section:** K-Means model setup, tuning, and comparison.

- [`src/pipeline.py`](src/pipeline.py#L142-L166), lines 142–166: builds text, genre, and numeric feature blocks, keeping genre features available for weight tuning.
- [`src/pipeline.py`](src/pipeline.py#L336-L345), lines 336–345: runs three-fold GridSearchCV to tune the number of clusters and genre weight, then creates the balanced feature matrix.
- [`src/pipeline.py`](src/pipeline.py#L276-L309), lines 276–309: adds the tuned K-Means model to the model comparison and evaluates its final labels.

**Topics to explain:** what K-Means does, what k means, why several k values are compared, how Silhouette helps select settings, and how genre weight affects grouping.

This file maps assigned sections. Each other team member should add their section after completing it and submit a commit or pull request from their own GitHub account; this file alone does not register their GitHub contribution.
