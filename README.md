
# ✈️ Flight Delay Prediction

## About the Project

I'm working on a machine learning model to predict whether a flight will depart at least 15 minutes late.

The goal is to make predictions **two hours before the scheduled departure**, using only information available at that moment.

I'm using historical U.S. flight data from January 2025, provided by the [Bureau of Transportation Statistics (BTS)](https://www.transtats.bts.gov/).

Through this project, I want to understand the factors associated with flight delays and build a complete machine learning workflow.

## 📊 Dataset

The original dataset contains **539,747 flights and 15 columns**.

After excluding cancelled flights and observations with missing target values, I kept **523,435 flights**.

The target variable is `DEP_DEL15`:

- `0` — departure delay below 15 minutes
- `1` — departure delay of 15 minutes or more

| Class | Flights | Percentage |
|---|---:|---:|
| Not delayed | 428,003 | 81.77% |
| Delayed | 95,432 | 18.23% |

The dataset is imbalanced, so accuracy alone is not enough to evaluate model performance.

## 🔍 Exploratory Data Analysis

I explored missing values, potential data leakage, and the relationship between flight characteristics and departure delays.

### Key Findings

| Feature | Observation |
|---|---|
| Origin and destination | Extreme delay rates often come from airports with small sample sizes. |
| Departure time | Delay rates increase from 8.07% at 06:00 to 25.01% at 20:00. |
| Distance | The relationship between distance and delays is not clearly linear. |
| Day of week | Sunday and Monday have the highest delay rates, while Wednesday has the lowest. |
| Airline | Delay rates vary across the 14 airlines. |
| Evening flights | 13 out of 14 airlines have higher delay rates for evening flights. |

One of the most interesting patterns I found was the difference between evening and non-evening flights.

| Departure period | Flights | Delay rate |
|---|---:|---:|
| Before 18:00 | 414,245 | 16.80% |
| 18:00–23:59 | 109,190 | 23.68% |

These findings show associations, not necessarily causal relationships.

## Data Leakage Prevention

Since predictions are made before departure, I excluded features that would not be available at the prediction point:

- `DEP_TIME`
- `DEP_DELAY`
- `CANCELLED`
- `CANCELLATION_CODE`
- `DIVERTED`

I also avoided replacing missing target values with zero.

The current model focuses on operated flights rather than predicting cancellations.

## ⚙️ Data Preprocessing

### Chronological Train-Validation Split

Since flight data is time-dependent, I used a chronological split instead of a random split.

| Dataset | Period | Flights | Delay rate |
|---|---|---:|---:|
| Training | January 1–24 | 404,662 | 20.22% |
| Validation | January 25–31 | 118,773 | 11.46% |

This allows the model to learn from historical data and be evaluated on a later period.

### Feature Engineering

I converted scheduled departure and arrival times from HHMM into minutes since midnight and applied cyclical encoding using a 1,440-minute cycle.

The original time columns were replaced with:

- `DEP_TIME_SIN`
- `DEP_TIME_COS`
- `ARR_TIME_SIN`
- `ARR_TIME_COS`

This preserves the cyclical nature of time.

### Feature Transformation

| Feature group | Features | Transformation |
|---|---|---|
| Categorical | ORIGIN, DEST, OP_UNIQUE_CARRIER, DAY_OF_WEEK | OneHotEncoder |
| Numerical | DISTANCE | StandardScaler |
| Cyclical | Departure and arrival sine/cosine features | Passthrough |

I fitted the encoder and scaler exclusively on training data to prevent data leakage.

Using `ColumnTransformer`, I combined the transformations into a single representation containing **684 features**.

| Dataset | Before | After |
|---|---|---|
| Training | (404662, 9) | (404662, 684) |
| Validation | (118773, 9) | (118773, 684) |

## 🤖 Baseline Model — Logistic Regression

I chose Logistic Regression as my first model because it is simple, interpretable, and provides a reference for future experiments.

I combined the ColumnTransformer and classifier into a Scikit-learn Pipeline.

### Model Configuration

| Hyperparameter | Value |
|---|---|
| C | 1.0 |
| Solver | lbfgs |
| Max iterations | 1000 |
| Class weight | None |

The model completed optimization in 80 iterations.

### Baseline Results

| Metric | Threshold 0.5 |
|---|---:|
| Accuracy | 88.41% |
| Precision | 20.85% |
| Recall | 0.40% |
| F1-score | 0.0078 |

Despite its high accuracy, the model detected only **54 out of 13,609 delayed flights**.

A majority-class baseline would achieve 88.54% accuracy, showing why accuracy can be misleading in imbalanced classification problems.

## 📈 Classification Threshold Analysis

Before changing the model, I wanted to understand whether the default classification threshold was contributing to the low recall.

I analyzed the predicted probability distribution and tested thresholds from 0.05 to 0.50 without retraining the model.

| Threshold | Accuracy | Precision | Recall | F1-score |
|---:|---:|---:|---:|---:|
| 0.05 | 12.02% | 11.47% | 99.40% | 0.2057 |
| 0.10 | 21.18% | 11.97% | 92.49% | 0.2119 |
| 0.15 | 38.03% | 13.05% | 77.85% | 0.2235 |
| **0.20** | **54.18%** | **14.18%** | **59.34%** | **0.2288** |
| 0.25 | 67.34% | 15.26% | 40.66% | 0.2220 |
| 0.30 | 76.87% | 16.24% | 24.51% | 0.1954 |
| 0.35 | 83.03% | 17.65% | 13.12% | 0.1505 |
| 0.40 | 86.58% | 19.54% | 5.49% | 0.0857 |
| 0.45 | 88.00% | 20.26% | 1.62% | 0.0299 |
| 0.50 | 88.41% | 20.85% | 0.40% | 0.0078 |

The best tested threshold was **0.20**, based on the validation F1-score.

Reducing the threshold improved recall and F1-score but also generated many more false positives.

I visualized the evaluation metrics across different thresholds to better understand the precision-recall trade-off.

## ROC and Precision-Recall Analysis

I generated the ROC and Precision-Recall curves to evaluate the model independently of a fixed classification threshold.

| Metric | Logistic Regression | Random baseline |
|---|---:|---:|
| ROC-AUC | 0.5862 | 0.5000 |
| Average Precision | 0.1501 | 0.1146 |

The model performs better than random predictions, but its ability to distinguish delayed from non-delayed flights remains limited.

This helped me understand that threshold adjustment alone is not enough.

## ⚖️ Handling Class Imbalance

### Balanced Class Weights

I calculated the balanced class weights using the training class distribution.

| Class | Observations | Individual weight | Total weight |
|---|---:|---:|---:|
| Not delayed (0) | 322,839 | 0.6267 | 202,331 |
| Delayed (1) | 81,823 | 2.4728 | 202,331 |

Each delayed flight receives approximately four times the weight of a non-delayed flight, while the total weight assigned to each class remains equal.

### Balanced Logistic Regression

I trained a second Logistic Regression model using `class_weight="balanced"`.

I kept the same features, training data, preprocessing steps, and remaining hyperparameters to isolate the effect of class weighting.

I also created a separate pipeline to preserve the original baseline model.

### Model Comparison

| Metric | Baseline (0.5) | Baseline (0.2) | Balanced (0.5) |
|---|---:|---:|---:|
| Accuracy | 88.41% | 54.18% | 54.84% |
| Precision | 20.85% | 14.18% | 14.23% |
| Recall | 0.40% | 59.34% | 58.53% |
| F1-score | 0.0078 | 0.2288 | 0.2290 |
| ROC-AUC | 0.5862 | 0.5862 | 0.5857 |
| Average Precision | 0.1501 | 0.1501 | 0.1496 |

### Confusion Matrix Comparison

| Metric | Baseline (0.5) | Baseline (0.2) | Balanced (0.5) |
|---|---:|---:|---:|
| True Negatives | 104,959 | 56,275 | 57,167 |
| False Positives | 205 | 48,889 | 47,997 |
| False Negatives | 13,555 | 5,534 | 5,643 |
| True Positives | 54 | 8,075 | 7,966 |

Class weighting improved recall and F1-score at the default threshold, but the results were very similar to those obtained through threshold tuning.

ROC-AUC and Average Precision remained almost unchanged. This suggests that class weighting did not meaningfully improve the model's ability to distinguish between classes.

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## 📁 Repository Structure

```
flight-delay-prediction/
├── .gitignore
├── 01_data_exploration.ipynb
└── README.md
```

## Project Progress

- [x] Problem definition
- [x] Data cleaning and missing value analysis
- [x] Exploratory Data Analysis
- [x] Data leakage prevention
- [x] Chronological train-validation split
- [x] Feature selection and engineering
- [x] Cyclical Encoding
- [x] One-Hot Encoding
- [x] Numerical feature scaling
- [x] ColumnTransformer
- [x] Machine Learning Pipeline
- [x] Baseline Logistic Regression
- [x] Confusion Matrix and classification metrics
- [x] Predicted probability analysis
- [x] Classification threshold tuning
- [x] Threshold performance visualization
- [x] ROC Curve and ROC-AUC
- [x] Precision-Recall Curve
- [x] Average Precision
- [x] Balanced class weight calculation and verification
- [x] Balanced Logistic Regression
- [x] Balanced model evaluation
- [x] Initial comparison with the baseline
- [ ] Balanced model threshold tuning
- [ ] Additional feature engineering
- [ ] Model comparison
- [ ] Hyperparameter tuning
- [ ] Final model selection
- [ ] Independent test set evaluation

## Running the Notebook

Install the required packages:

```bash
pip install pandas numpy matplotlib scikit-learn jupyter
```

Download the January 2025 flight data from the [BTS website](https://www.transtats.bts.gov/) and save it as `flightinfo.csv` in the project directory.

The dataset is not included in the repository.

Open the notebook:

```bash
jupyter notebook 01_data_exploration.ipynb
```

## What's Next?

My next step is to analyze different classification thresholds for the balanced model and complete the comparison with the baseline.

I also want to explore additional features and more complex models to improve class discrimination.

Since the exploratory analysis covered the entire January dataset and the validation set was used for model evaluation and threshold selection, I plan to evaluate the final model on an independent future period.

This project is still in progress.
