# Spaceship Titanic - Passenger Transport Prediction

## Overview
This repository contains a machine learning pipeline for the [Kaggle Spaceship Titanic Competition](https://www.kaggle.com/competitions/spaceship-titanic). The goal is to predict whether a passenger was transported to an alternate dimension during the spaceship's collision with a spacetime anomaly.

The solution uses an **XGBoost Classifier** and focuses on robust feature engineering and data preprocessing to extract meaningful patterns from the raw passenger data.

## Preprocessing & Feature Engineering
The core of the data pipeline (`preprocess_data`) performs the following steps:
- **Missing Value Handling:** Imputes missing binary flags (`CryoSleep`, `VIP`) and spending categories with `0`.
- **Expense Aggregation:** Creates a new `TotalSpent` feature by summing up expenditures across `RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, and `VRDeck`.
- **Cabin Details Extraction:** Splits the `Cabin` feature into three distinct variables: `Cabin_Deck`, `Cabin_Num`, and `Cabin_Side`.
- **Passenger Group Dynamics:** Extracts group information from `PassengerId` to calculate `PeoplesPerGroup`, representing the size of the traveling party. 
- **Categorical Encoding:** Applies One-Hot Encoding to `HomePlanet`, `Destination`, `Cabin_Deck`, and `Cabin_Side`.
- **Feature Pruning:** Removes unused categorical or identifier columns like `Name`, `Cabin`, and `PassengerId` to reduce noise.

## Modeling
- **Algorithm:** `XGBClassifier`
- **Hyperparameters:** `n_estimators=1000`, `learning_rate=0.01`
- **Validation:** Early stopping (50 rounds) evaluated on a 20% validation split.
- **Evaluation Metrics:** Accuracy Score and Confusion Matrix.
- **Validation Score**: The model achieves a Public Leaderboard Score of **0.80406** placing it in the Top 20% of the competition.


## How to Run
1. Download `train.csv` and `test.csv` from the [Kaggle Competition Page](https://www.kaggle.com/competitions/spaceship-titanic).
2. Ensure the file paths in the notebook match your local directory structure.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the Jupyter Notebook to train the pipeline and generate the final `submission.csv`.