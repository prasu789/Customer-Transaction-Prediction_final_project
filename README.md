# Customer Transaction Prediction

## Project Overview

This project uses machine learning to predict whether a customer will
make a transaction (`target = 1`) or not (`target = 0`). It is a binary
classification problem built around a dataset containing 200 anonymized
numerical predictor features, an identifier column (`ID_code`), and a
target column (`target`).

The Jupyter Notebook follows an end-to-end machine learning workflow:
data loading, data understanding, data quality checks, exploratory
analysis, data splitting, model training, validation-based model
comparison, threshold tuning, final testing, and feature-importance
analysis where supported.

## Project Objectives

-   Understand the structure and quality of the customer transaction
    dataset.
-   Examine the distribution of the target classes and identify class
    imbalance.
-   Prepare the data for machine learning.
-   Train and compare multiple classification algorithms.
-   Select a model using validation PR-AUC.
-   Tune the classification threshold using validation F1-score.
-   Evaluate the selected model on a separate test set.
-   Identify important features when the selected algorithm supports
    feature importance.

## Dataset Description

The notebook expects a CSV dataset with the following structure:

-   `ID_code`: customer/record identifier. This column is excluded from
    model training.
-   `target`: binary outcome, where `0` represents no transaction and
    `1` represents a transaction.
-   Predictor features: 200 anonymized numerical columns used to train
    the models.

The notebook currently uses a local Windows file path. Change
`DATA_PATH` in the dataset-loading cell to match your own file location.

For example, if the CSV file is in the same folder as the notebook:

``` python
DATA_PATH = "train.csv"
df = pd.read_csv(DATA_PATH)
```

The dataset file is not included automatically with this README. Place
the required CSV in your project folder and ensure its name and path
match `DATA_PATH`.

## Project Workflow

### 1. Importing libraries

The notebook uses Python libraries for data manipulation, visualisation,
and machine learning, including NumPy, Pandas, Matplotlib, and
Scikit-learn.

### 2. Loading the dataset

The CSV file is loaded into a Pandas DataFrame. The notebook displays
the dataset dimensions and a preview of the records.

### 3. Initial data understanding

The notebook checks: - Number of rows and columns. - Column names. -
Data-type distribution. - Values and counts in the target column.

### 4. Data quality assessment

The notebook examines: - Missing values. - Duplicate complete rows. -
Duplicate `ID_code` values. - Unique target values. - Number of
predictor features. - Whether predictor columns are numeric.

The identifier and target columns are excluded from the predictor
feature list.

### 5. Target distribution and class imbalance

The target class counts and percentages are calculated and visualised.
The notebook notes that the dataset is imbalanced, with approximately
90% of records in class `0`. This makes it important to evaluate
minority-class performance rather than relying on accuracy alone.

### 6. Descriptive statistics

Descriptive statistics are generated for the predictor features to
inspect their distributions, central values, spread, and ranges.

### 7. Feature-level checks

The notebook reviews missing values by feature, identifies low-variance
features, and displays the strongest absolute pairwise correlations
among predictor variables.

### 8. Preparing data for modelling

-   `X` contains the predictor features.
-   `y` contains the integer target values.
-   The data is split using stratified sampling:
    -   70% training data.
    -   15% validation data.
    -   15% test data.
-   `random_state=42` is used for reproducibility.
-   Stratification helps preserve the target-class proportions across
    the splits.

### 9. Classification models

The notebook defines and trains four classification algorithms:

1.  **Logistic Regression** -- a linear classification model using
    feature scaling and class weighting.
2.  **Random Forest** -- an ensemble of decision trees using
    class-balanced subsampling.
3.  **Extra Trees** -- an ensemble of highly randomised decision trees
    with class weighting.
4.  **Histogram Gradient Boosting** -- a boosting algorithm that builds
    trees sequentially to improve predictions.

Median imputation is included in the model pipelines to handle missing
numerical values. Standard scaling is applied to Logistic Regression.

### 10. Model training and validation comparison

Each model is trained on the training set and evaluated on the
validation set. Training and validation times are also recorded.

The notebook calculates:

  -----------------------------------------------------------------------
  Metric                              Description
  ----------------------------------- -----------------------------------
  Accuracy                            Overall proportion of correct
                                      predictions.

  Precision                           Proportion of predicted positive
                                      cases that are actually positive.

  Recall                              Proportion of actual positive cases
                                      correctly identified.

  F1-score                            Harmonic mean of precision and
                                      recall.

  ROC-AUC                             Measures how well the model ranks
                                      positive cases above negative
                                      cases.

  PR-AUC                              Summarises precision-recall
                                      performance and is useful for
                                      imbalanced datasets.
  -----------------------------------------------------------------------

The validation results are sorted by PR-AUC in descending order.

### 11. Visual model comparison

A bar chart compares validation ROC-AUC, PR-AUC, and F1-score for the
trained models.

### 12. Model selection and threshold tuning

The model with the highest validation PR-AUC is selected as the
candidate model. The notebook tests classification thresholds from 0.10
to 0.90 and selects the threshold that gives the highest validation
F1-score.

This allows the classification decision threshold to be adjusted rather
than automatically relying on 0.50.

### 13. Final test evaluation

The selected model and tuned threshold are applied to the separate test
set. The notebook reports: - Accuracy - Precision - Recall - F1-score -
ROC-AUC - PR-AUC - Classification report

The test set is kept separate from model selection and threshold tuning
so it can provide a more independent estimate of final performance.

### 14. Confusion matrix and evaluation curves

The notebook visualises: - Confusion matrix. - ROC curve. -
Precision-recall curve.

These plots help examine correct predictions, false positives, false
negatives, and the model's ranking performance.

### 15. Feature importance

If the selected model exposes `feature_importances_`, the notebook
displays and plots the top 20 features. If the selected model does not
support this attribute, the notebook reports that tree-based feature
importance is unavailable for that model.

### 16. Model comparison report

A validation comparison report is generated for all trained models,
including accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC.
The best model is identified using validation PR-AUC.

### 17. Challenges faced and techniques used

The notebook discusses challenges including: - Anonymized feature
names. - Imbalanced target classes. - A large number of predictor
features. - Excluding the identifier column. - Handling missing data. -
Reducing the risk of model overfitting through separate training,
validation, and test sets.

## Technologies Used

-   Python
-   Jupyter Notebook
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn

## Installation

Install the required packages:

``` bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

## How to Run the Project

1.  Download or clone this repository.

2.  Place the required dataset CSV file in the project folder.

3.  Open the notebook and update `DATA_PATH` to the correct CSV
    location.

4.  Install the required Python libraries.

5.  Start Jupyter Notebook:

    ``` bash
    jupyter notebook
    ```

6.  Open `Customer_Transaction_Prediction(1).ipynb`.

7.  Run the cells in order, from the beginning to the conclusion.

8.  Review the generated model comparison table and final test metrics.

## Suggested Repository Structure

``` text
Customer-Transaction-Prediction/
│
├── Customer_Transaction_Prediction(1).ipynb
├── train.csv
└── README.md
```

The dataset filename shown above is an example. Use the actual filename
expected by your notebook. If the dataset is restricted or too large to
upload to GitHub, keep it out of the repository and add instructions for
obtaining it.

## Important Notes

-   The notebook expects the target column to be named `target` and the
    identifier column to be named `ID_code`.
-   The predictor features are expected to be numeric.
-   The notebook uses a fixed random state (`42`) so the data split and
    model training are reproducible.
-   PR-AUC is used as the primary model-selection metric because the
    target classes are imbalanced.
-   The classification threshold is tuned on validation data, not on the
    test data.
-   The final test metrics should be taken from the notebook output
    after running all cells. Do not add assumed or fabricated
    performance values to the project report.
-   The model comparison report in section 16 uses a fixed 0.50
    threshold for its comparison table, while the final selected-model
    evaluation uses the F1-optimised validation threshold.

## Conclusion

This project demonstrates an end-to-end machine learning approach to
customer transaction prediction. It includes data inspection,
class-imbalance analysis, stratified data splitting, preprocessing
pipelines, training and comparison of four classification models,
threshold tuning, and final test evaluation.

The final selected model is the model with the highest validation
PR-AUC. Its performance is then assessed on the held-out test set using
multiple classification metrics and visual evaluation tools. The actual
selected model name and test scores should be added to the project
summary after executing the notebook.
