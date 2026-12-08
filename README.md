# Predicting Oral Temperature and Fever from Infrared Thermography

Machine Learning coursework (MSc Data Science, 2026-27).

The notebook uses thermal readings taken from infrared images of the face, together with the room conditions and some information about the subject, to:

1. predict the oral temperature (regression of `aveOralF`), and
2. predict fever, defined as `aveOralF` > 37.5 °C (classification).

## Data

[Infrared Thermography Temperature Dataset](https://archive.ics.uci.edu/dataset/925/infrared+thermography+temperature+dataset) from the UCI Machine Learning Repository (1020 subjects, 33 features). The notebook downloads it the first time it runs.

## What the notebook does

- Replaces 10% of the values of two thermal features with missing values, then splits the data 80/20 with stratified sampling on fever.
- Explores the training data (correlations, scatter matrices, fever by group, data errors).
- Compares three imputers (median, KNNImputer and IterativeImputer with a random forest) and builds the preparation pipeline.
- Selects features with Lasso (regression) and L1 logistic regression (classification).
- Trains and tunes with cross-validation: kNN, linear and logistic regression (also with Ridge, Lasso and Elastic Net penalties), polynomial regression with Ridge, neural networks with L1, L2 and Dropout (keras-tuner), random forest and XGBoost.
- Chooses a decision threshold for fever that gives a recall of at least 0.90, and evaluates the best models on the test set.

## Main results

| Task | Chosen model | Test result |
|---|---|---|
| Oral temperature | Neural network | RMSE 0.223 °C |
| Fever | Random forest (threshold 0.087) | 11 of 12 fever cases found, 16 false alarms among 192 subjects |

The most predictive features are the maximum temperature of the whole face (`T_Max1`), the mouth temperatures and the temperatures of the inner corners of the eyes.

## How to run

```
pip install -r requirements.txt
jupyter notebook infrared_thermography.ipynb
```

The notebook was run with Python 3.13, scikit-learn 1.9.1, TensorFlow 2.21 and XGBoost 3.4. A full run takes about 10 to 15 minutes, mostly for the neural network tuning.

## Reference

Wang, Q., Zhou, Y., Ghassemi, P., McBride, D., Casamento, J. and Pfefer, T. (2022). Infrared Thermography for Measuring Elevated Body Temperature: Clinical Accuracy, Calibration, and Evaluation. Sensors, 22(1), 215.
