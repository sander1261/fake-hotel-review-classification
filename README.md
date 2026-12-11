## Running the code

Install Python and the required packages:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python datamining.py
```

The script downloads the dataset directly from [GitHub](https://github.com/MichiganNLP/multilingual_reviews_deception), keeps the English reviews, trains and evaluates the models, and saves the results in a `results` folder.

The training and hyperparameter searches can take a while, especially for the decision tree and random forest.

## Results

All results are produced by `datamining.py`:

| File | Contents |
| --- | --- |
| `model_results.csv` | Test accuracy, precision, recall and F1 for all five models |
| `tuning_results.csv` | Selected hyperparameters and validation or OOB scores |
| `feature_importance.csv` | Up to five most important features per model, with separate class directions for the linear classifiers |
| `mcnemar_results.csv` | Four classifier comparisons, including the 2×2 table counts, statistics and p-values |
| `sentiment_results.csv` | Random forest accuracy and error rates for positive and negative reviews |
| `sentiment_test.csv` | Statistical test for the difference between positive and negative reviews |
