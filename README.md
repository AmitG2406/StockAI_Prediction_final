# 📈 StockAI Analytics
### AI-Based Stock Market Trading Recommendation System Using Machine Learning

StockAI Analytics is a machine learning-based stock market recommendation system that analyzes historical NSE stock data and predicts the next trading session's market direction.

Using technical indicators and a Decision Tree classifier, the system generates three types of recommendations:

- 🟢 BUY
- 🟡 HOLD
- 🔴 SELL

The project features an interactive Streamlit dashboard for RELIANCE stock analysis and a separate multi-stock application supporting external NSE CSV uploads.

## 🚀 Key Features

- Historical NSE stock market data analysis.
- Automated data cleaning and preprocessing.
- Technical indicator calculation (SMA, RSI, Daily Returns).
- Decision Tree classification.
- BUY, HOLD and SELL predictions.
- Hyperparameter tuning and model evaluation.
- Interactive Streamlit dashboards.
- Stock charts and technical visualizations.
- Prediction probabilities.
- External stock CSV upload.
- Downloadable prediction reports.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Development | Jupyter Notebook |
| Model Storage | Joblib |

## 📊 Dataset

**Dataset:** `RELIANCE_NSE_5Y_Historical_Data.csv`

**Source:** National Stock Exchange of India (NSE)

- Historical Period: 5 Years
- Raw Records: 1,260
- Processed Records: 1,192
- Labeled Records: 1,191

### Technical Indicators

1. SMA 20
2. SMA 50
3. RSI 14
4. Daily Return
5. Price to SMA 20
6. Price to SMA 50

### Target Classification

| Prediction | Condition |
|---|---|
| BUY | Next-session return ≥ 1% |
| HOLD | Return between -1% and +1% |
| SELL | Next-session return ≤ -1% |

## 🧠 Machine Learning Model

The project uses a supervised **Decision Tree Classifier** with Gini impurity.

Model configurations evaluated:
- Standard Decision Tree
- Class-Balanced Decision Tree
- Optimized Decision Tree
- Majority-Class Baseline

**Selected Hyperparameters:**
- Maximum Depth: 10
- Minimum Samples Split: 40
- Minimum Samples Leaf: 5
- Random State: 42
- Hyperparameter Configurations: 144

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 832 |
| Validation | 178 |
| Testing | 179 |

Chronological splitting was used to reduce data leakage.

## 📈 Model Performance

Independent test dataset results:

| Metric | Baseline | Optimized Decision Tree |
|---|---:|---:|
| Accuracy | 59.22% | 44.13% |
| Macro Precision | 0.1974 | 0.3444 |
| Macro Recall | 0.3333 | 0.3253 |
| Macro F1 | 0.2480 | 0.3012 |

The optimized model improved macro F1-score over the baseline but achieved lower accuracy. The results indicate limited predictive reliability and weak generalization.

## 🏗️ System Architecture

**Training Pipeline**

```text
NSE Historical Data
        ↓
Data Preprocessing
        ↓
Feature Engineering
        ↓
Chronological Splitting
        ↓
Decision Tree Training
        ↓
Hyperparameter Tuning
        ↓
Model Evaluation
        ↓
Model Export (Joblib)
```

**Prediction Pipeline**

```text
NSE CSV Upload
      ↓
Data Validation
      ↓
Technical Indicators
      ↓
Trained ML Model
      ↓
BUY / HOLD / SELL
      ↓
Streamlit Dashboard
      ↓
Downloadable Reports
```

## 💻 Streamlit Applications

**1. Original RELIANCE Dashboard**
- Stock analysis and technical indicators.
- Trading recommendations.
- Interactive charts and prediction scores.

**2. Multi-Stock Dashboard**
- External NSE CSV uploads.
- Automated preprocessing and feature extraction.
- Predictions using the saved model.
- Downloadable prediction reports.

The multi-stock application performs inference using the existing trained model; it does not retrain on uploaded stocks.

## 📁 Project Structure

```text
StockAI-Analytics/
│
├── Stock_Market_trading_AI.ipynb
├── app.py
├── multi_stock_app.py
│
├── models/
│   ├── decision_tree_model.joblib
│   └── model_metadata.json
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── classification_report.csv
│   ├── test_model_comparison.csv
│   ├── feature_importance.png
│   └── final_testing_report.csv
│
├── requirements.txt
└── README.md
```

## ⚡ Installation & Execution

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd StockAI-Analytics
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Run RELIANCE Dashboard**

```bash
streamlit run app.py
```

**4. Run Multi-Stock Dashboard**

```bash
python -m streamlit run multi_stock_app.py --server.port 8502
```

Open the local URL displayed in your terminal.

## 🔮 Future Scope

- Implement Random Forest and Logistic Regression.
- Explore LSTM-based stock prediction.
- Expand training to multiple NSE stocks.
- Introduce walk-forward validation.
- Improve prediction probability calibration.
- Implement backtesting with transaction costs.
- Integrate explainable AI.
- Explore live market data integration.
- Deploy the application to the cloud.

**Disclaimer:** This project is developed for educational and research purposes. Predictions are not guaranteed and should not be treated as financial or investment advice.

## Conclusion

stockAI Analytics demonstrates the practical application of machine learning in financial market analysis through data preprocessing, feature engineering, decision tree classification, and interactive visualization. 
The project represents Innovation, Learning, Understanding, Machine intelligence, and Judgment.
