
# ✈️ Flight Delay Prediction

## About the Project

I'm building a machine learning model to predict whether a flight will depart at least 15 minutes late, two hours before its scheduled departure.

With my background in Aerospace Engineering and my interest in Data Science and Machine Learning, I wanted to work on a project that combines both fields.

My goal is to understand the factors associated with flight delays and build a complete machine learning workflow.

## 📊 Dataset

I'm using historical U.S. flight data from January 2025, provided by the [Bureau of Transportation Statistics (BTS)](https://www.transtats.bts.gov/).

- Original dataset: 539,747 flights and 15 columns
- Cleaned dataset: 523,435 flights
- Target variable: `DEP_DEL15`
- Problem type: Binary Classification

| Class | Flights | Percentage |
|---|---:|---:|
| Not delayed | 428,003 | 81.77% |
| Delayed | 95,432 | 18.23% |

I excluded cancelled flights, observations with missing target values, and features that would not be available at prediction time.

## 🔍 Exploratory Data Analysis

I explored missing values, feature distributions, class imbalance, and the relationship between flight characteristics and departure delays.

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

### Feature Transformation

| Features | Transformation |
|---|---|
| Origin, destination, airline, day of week | One-Hot Encoding |
| Distance | StandardScaler |
| Scheduled departure and arrival times | Cyclical Encoding |

I used sine and cosine transformations to preserve the cyclical nature of time.

I combined the feature transformations using `ColumnTransformer` and integrated it into a Scikit-learn Pipeline.

All preprocessing parameters were learned from training data only.

The initial preprocessing resulted in 684 encoded features.

## 🤖 Baseline Model — Logistic Regression

I chose Logistic Regression as my baseline because it is simple, interpretable, and provides a reference for further experiments.

At the default threshold of 0.50, the model achieved 88.41% accuracy but detected only 54 out of 13,609 delayed flights.

This showed me why accuracy alone can be misleading in imbalanced classification problems.

### Threshold Tuning

I tested different classification thresholds without retraining the model.

The best tested threshold was 0.20, increasing the F1-score from 0.0078 to 0.2288.

However, improving recall also increased the number of false positives.

## ⚖️ Handling Class Imbalance

I trained a second Logistic Regression model using `class_weight="balanced"` while keeping the remaining parameters unchanged.

| Class | Weight |
|---|---:|
| Not delayed | 0.6267 |
| Delayed | 2.4728 |

After testing thresholds from 0.05 to 0.95, the best tested threshold was 0.50.

Although class weighting improved recall at the default threshold, ROC-AUC and Average Precision remained almost unchanged.

I decided to focus on feature engineering rather than further threshold adjustments.

## 🧩 Advanced Feature Engineering

### Route Feature

I created a new categorical feature, `ROUTE`, by combining the origin and destination airports.

Example: `JFK` + `LAX` → `JFK_LAX`

The idea was to capture route-specific patterns that the baseline model could not learn directly from the individual airports.

### Rare Route Analysis

The training dataset contained 5,644 unique routes, with a highly variable frequency distribution.

| Statistic | Value |
|---|---:|
| Mean flights per route | 71.70 |
| Median flights per route | 45 |
| Standard deviation | 84.87 |
| Minimum frequency | 1 |
| Maximum frequency | 759 |
| Rare routes | 928 |
| Rare routes percentage | 16.44% |
| Flights on rare routes | 1.30% |

Since a relatively large number of routes represented a small percentage of flights, I decided to group routes with fewer than 10 training observations into an `OTHER` category.

### Rare Category Grouping

I created `ROUTE_GROUPED` using a grouping rule learned exclusively from training data.

| Statistic | Value |
|---|---:|
| Categories before grouping | 5,644 |
| Categories after grouping | 4,717 |
| Category reduction | 16.42% |
| Training flights grouped as OTHER | 5,265 |
| Validation flights grouped as OTHER | 1,153 |

I also identified three previously unseen routes in validation, representing five flights. All were successfully mapped to `OTHER`.

No flight observations were removed.

### Route Model

I trained another Logistic Regression model with `ROUTE_GROUPED`, keeping the original features and hyperparameters unchanged.

The number of encoded features increased from 684 to 5,401.

I also created a reusable `evaluate_thresholds()` function to avoid repeating the same evaluation code for every model.

I checked the function against the original baseline threshold analysis before applying it to the route model.

## 📈 Model Comparison

The following results were obtained on the validation set using the best tested threshold for each model, except for the default baseline.

| Metric | Baseline | Tuned Baseline | Balanced | Route Model |
|---|---:|---:|---:|---:|
| Threshold | 0.50 | 0.20 | 0.50 | 0.20 |
| Accuracy | 88.41% | 54.18% | 54.84% | 55.62% |
| Precision | 20.85% | 14.18% | 14.23% | 14.66% |
| Recall | 0.40% | 59.34% | 58.53% | 59.60% |
| F1-score | 0.0078 | 0.2288 | 0.2290 | **0.2353** |
| ROC-AUC | 0.5862 | 0.5862 | 0.5857 | **0.5971** |
| Average Precision | 0.1501 | 0.1501 | 0.1496 | **0.1573** |

### What I Learned

Threshold tuning and class weighting improved recall but did not meaningfully improve class discrimination.

Adding route-specific information improved all three main evaluation metrics compared to the tuned baseline:

- F1-score: +2.84%
- ROC-AUC: +1.85%
- Average Precision: +4.79%

These are relative improvements.

Although the improvement is modest, the results suggest that route-specific interactions provide useful predictive information.

I decided to keep `ROUTE_GROUPED` for further experiments.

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
- [x] Threshold tuning
- [x] ROC and Precision-Recall analysis
- [x] Class weighting
- [x] Balanced model evaluation
- [x] Route feature engineering
- [x] Rare category analysis and grouping
- [x] Unseen category handling
- [x] Route model training and evaluation
- [x] Reusable threshold evaluation function
- [x] Route model threshold tuning
- [ ] Airline-airport interaction
- [ ] Additional feature engineering
- [ ] Advanced models and model comparison
- [ ] Hyperparameter tuning
- [ ] Final model selection
- [ ] Independent test set evaluation

## Running the Project

Install the required packages:

    pip install pandas numpy matplotlib scikit-learn jupyter

Download the January 2025 flight data from the BTS website and save it as `flightinfo.csv` in the project directory.

The dataset is not included in the repository.

Open the notebook:

    jupyter notebook 01_data_exploration.ipynb

## What's Next?

My next step is to investigate airline-airport interactions and explore additional features that may improve predictive performance.

I also plan to experiment with more complex algorithms and compare their performance with Logistic Regression.

Since the exploratory analysis covered the entire January dataset and the validation set was used for model and threshold selection, I will evaluate the final model on an independent future dataset.

**Project status: In progress.**
