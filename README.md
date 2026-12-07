
# ✈️ Flight Delay Prediction

## About the Project

I'm building a machine learning model to predict whether a flight will depart at least 15 minutes late, two hours before its scheduled departure.

With my background in Aerospace Engineering and my interest in Data Science and Machine Learning, I wanted to work on a project that combines both fields.

My goal is to understand the factors associated with flight delays and build a complete machine learning workflow, from data exploration to model evaluation.

## 📊 Dataset

I'm using historical U.S. flight data from January 2025, provided by the [Bureau of Transportation Statistics (BTS)](https://www.transtats.bts.gov/).

- Original dataset: 539,747 flights and 15 columns
- Cleaned dataset: 523,435 flights
- Target variable: `DEP_DEL15`
- Prediction type: Binary Classification

| Class | Flights | Percentage |
|---|---:|---:|
| Not delayed | 428,003 | 81.77% |
| Delayed | 95,432 | 18.23% |

I excluded cancelled flights, missing target values, and features that would not be available at prediction time to reduce the risk of data leakage.

## 🔍 Exploratory Data Analysis

I analyzed missing values, feature distributions, class imbalance, and the relationship between flight characteristics and departure delays.

### Key Findings

- Departure delay rates increase from 8.07% at 06:00 to 25.01% at 20:00.
- Evening flights have a delay rate of 23.68%, compared to 16.80% before 18:00.
- 13 out of 14 airlines have higher delay rates for evening flights.
- Sunday and Monday have the highest delay rates, while Wednesday has the lowest.
- The relationship between distance and delays is not clearly linear.
- Extreme airport delay rates are often associated with small sample sizes.

These findings represent associations rather than causal relationships.

## ⚙️ Data Preprocessing

I used a chronological split instead of a random split because flight data is time-dependent.

| Dataset | Period | Flights | Delay rate |
|---|---|---:|---:|
| Training | January 1–24 | 404,662 | 20.22% |
| Validation | January 25–31 | 118,773 | 11.46% |

The difference in delay rates between the two periods is also an important consideration when evaluating the models.

### Feature Transformation

| Features | Transformation |
|---|---|
| Origin, destination, airline, day of week | One-Hot Encoding |
| Distance | StandardScaler |
| Scheduled departure and arrival times | Cyclical Encoding |

I used sine and cosine transformations to preserve the cyclical nature of time.

The preprocessing steps were combined using `ColumnTransformer` and integrated into a Scikit-learn Pipeline.

After preprocessing, the initial 9 features were transformed into 684 features.

## 🤖 Baseline Model — Logistic Regression

I chose Logistic Regression as my baseline because it is simple, interpretable, and provides a reference for further experiments.

At the default classification threshold of 0.50, the model achieved 88.41% accuracy but detected only 54 out of 13,609 delayed flights.

This showed me why accuracy alone is not a reliable metric for imbalanced classification problems.

### Threshold Tuning

I analyzed the predicted probabilities and tested different classification thresholds without retraining the model.

The best tested threshold was **0.20**, based on the validation F1-score.

Reducing the threshold improved recall but also increased the number of false positives.

## ⚖️ Handling Class Imbalance

I trained a second Logistic Regression model using `class_weight="balanced"`, keeping the same features, preprocessing steps, and remaining hyperparameters.

The calculated class weights were:

| Class | Weight |
|---|---:|
| Not delayed | 0.6267 |
| Delayed | 2.4728 |

I also tested classification thresholds from 0.05 to 0.95 for the balanced model. The best tested threshold was 0.50.

### Model Comparison

| Metric | Baseline (0.50) | Baseline (0.20) | Balanced (0.50) |
|---|---:|---:|---:|
| Accuracy | 88.41% | 54.18% | 54.84% |
| Precision | 20.85% | 14.18% | 14.23% |
| Recall | 0.40% | 59.34% | 58.53% |
| F1-score | 0.0078 | 0.2288 | 0.2290 |
| ROC-AUC | 0.5862 | 0.5862 | 0.5857 |
| Average Precision | 0.1501 | 0.1501 | 0.1496 |

### What I Learned

Both threshold tuning and class weighting improved recall and F1-score at their selected operating points. However, class weighting did not meaningfully improve ROC-AUC or Average Precision.

This suggests that further improvements should focus on feature engineering and model selection rather than threshold adjustment alone.

## 🧩 Advanced Feature Engineering

### Route Feature

I created a new categorical feature, `ROUTE`, by combining the origin and destination airports.

For example, `JFK` and `LAX` become `JFK_LAX`.

The idea is to capture route-specific patterns that may not be learned from the two airports independently.

Initial training data analysis:

| Statistic | Value |
|---|---:|
| Unique routes | 5,644 |
| Most frequent route | HNL_OGG |
| Maximum route frequency | 759 |
| Minimum route frequency | 1 |

Since this feature has high cardinality, I'm investigating the distribution of route frequencies before adding it to the model.

## 🛠️ Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Git

## 📁 Repository Structure

    flight-delay-prediction/
    ├── .gitignore
    ├── 01_data_exploration.ipynb
    └── README.md

## Project Progress

- [x] Problem definition and data collection
- [x] Data cleaning and leakage prevention
- [x] Exploratory Data Analysis
- [x] Chronological train-validation split
- [x] Feature engineering and preprocessing
- [x] Baseline Logistic Regression
- [x] Classification threshold tuning
- [x] ROC and Precision-Recall analysis
- [x] Balanced class weight calculation
- [x] Balanced Logistic Regression
- [x] Balanced model threshold tuning
- [x] Logistic Regression model comparison
- [x] Route feature creation
- [ ] Rare route analysis
- [ ] Advanced feature engineering
- [ ] Advanced models and model comparison
- [ ] Hyperparameter tuning
- [ ] Independent test set evaluation
- [ ] Final model selection

## Running the Project

Install the required packages:

    pip install pandas numpy matplotlib scikit-learn jupyter

Download the January 2025 flight data from the BTS website and save it as `flightinfo.csv` in the project directory.

The dataset is not included in the repository.

Open the notebook:

    jupyter notebook 01_data_exploration.ipynb

## What's Next?

I'm currently exploring additional features to improve the model's predictive ability. I also plan to experiment with more complex algorithms and evaluate the final model on an independent future dataset.

Since the exploratory analysis covered the entire January dataset and the validation set was used for model and threshold evaluation, an independent test set is needed to assess generalization.

**Project status: In progress.**
