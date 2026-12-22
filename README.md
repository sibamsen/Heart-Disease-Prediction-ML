
# Heart Disease Prediction — Comparative Machine Learning Analysis

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Classification-blue?style=for-the-badge)

## 📌 Project Overview

This project presents a comparative evaluation of six supervised machine learning algorithms for binary heart disease prediction using the Cleveland subset of the UCI Heart Disease dataset.

The objective is to develop a systematic machine learning workflow that compares classification algorithms under consistent preprocessing, training, hyperparameter optimization, and evaluation conditions.

Rather than selecting a model solely based on accuracy, the project considers multiple performance metrics, cross-validation consistency, and model interpretability.

This project was developed as part of the Advanced Machine Learning coursework during my M.Tech in Artificial Intelligence at Amity University, Noida, India.

---

## 🎯 Project Objectives

- Perform exploratory data analysis to understand clinical feature distributions and relationships.
- Handle missing values and preprocess numerical and categorical attributes.
- Implement and compare six supervised machine learning classifiers.
- Optimize model hyperparameters using GridSearchCV.
- Evaluate model performance using stratified five-fold cross-validation.
- Compare baseline and optimized classification performance.
- Select the final model using the mean cross-validation F1-score.
- Analyze classification errors using confusion matrices.
- Evaluate classification performance using ROC curves and ROC-AUC.
- Interpret model behaviour through permutation feature importance.

---

## 📊 Dataset Description

The project uses the Cleveland Heart Disease dataset obtained from the UCI Machine Learning Repository.

| Attribute | Description |
|---|---|
| Dataset | Cleveland Heart Disease |
| Total observations | 303 |
| Input features | 13 |
| Target variable | `num` |
| Numerical features | 5 |
| Categorical features | 8 |
| Classification type | Binary classification |
| Training samples | 242 |
| Testing samples | 61 |
| Train-test split | 80:20 (Stratified) |

### Input Features

| Feature | Description |
|---|---|
| `age` | Age in years |
| `sex` | Sex of the patient |
| `cp` | Chest pain type |
| `trestbps` | Resting blood pressure |
| `chol` | Serum cholesterol |
| `fbs` | Fasting blood sugar indicator |
| `restecg` | Resting electrocardiographic results |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment |
| `ca` | Number of major vessels coloured by fluoroscopy |
| `thal` | Thallium stress test result |

### Target Variable Transformation

The original target variable contains values ranging from 0 to 4. These values were converted into a binary classification target.

| Original Target | Binary Class | Interpretation |
|---|---|---|
| 0 | 0 | No Heart Disease |
| 1, 2, 3, 4 | 1 | Heart Disease |

### Class Distribution

| Class | Samples | Percentage |
|---|---:|---:|
| No Heart Disease | 164 | 54.13% |
| Heart Disease | 139 | 45.87% |
| **Total** | **303** | **100%** |

### Missing Values

- `ca`: 4 missing values
- `thal`: 2 missing values

Missing values were handled within the preprocessing pipeline.

**Dataset source:** [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)

**Dataset DOI:** [10.24432/C52P4X](https://doi.org/10.24432/C52P4X)

---

## 🛠️ Technologies and Tools

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook |
| Model Optimization | GridSearchCV |
| Model Validation | Stratified Five-Fold Cross-Validation |
| Model Interpretability | Permutation Feature Importance |
| Research Documentation | IEEE-style Research Manuscript |

---


## ⚙️ Machine Learning Workflow

```mermaid
flowchart TD
    A["UCI Cleveland Heart Disease Dataset"] --> B["Data Inspection"]
    B --> C["Exploratory Data Analysis"]
    C --> D["Binary Target Transformation"]
    D --> E["Stratified 80:20 Train-Test Split"]
    E --> F["Training Dataset"]
    E --> G["Hold-Out Test Dataset"]
    F --> H["Preprocessing Pipeline"]
    H --> I["Baseline Model Evaluation"]
    I --> J["GridSearchCV and Hyperparameter Optimization"]
    J --> K["Stratified Five-Fold Cross-Validation"]
    K --> L["Model Ranking Using Mean CV F1-Score"]
    L --> M["Final Model Selection"]
    M --> N["Hold-Out Test Evaluation"]
    G --> N
    N --> O["Confusion Matrix and ROC Analysis"]
    N --> P["Permutation Feature Importance"]
    O --> Q["Results and Research Findings"]
    P --> Q

    style A fill:#1565C0,color:#fff
    style E fill:#6A1B9A,color:#fff
    style J fill:#E65100,color:#fff
    style M fill:#2E7D32,color:#fff
    style Q fill:#1565C0,color:#fff
```

---

## 🔍 Exploratory Data Analysis

Exploratory data analysis was conducted to understand the structure, quality, and statistical characteristics of the dataset.

The analysis included:

- Dataset structure and descriptive statistics
- Missing-value analysis
- Target class distribution
- Numerical feature distributions
- Categorical feature distributions
- Correlation analysis
- Identification of potentially outlying observations
- Relationships between input features and the binary target

The findings were used to guide the preprocessing strategy and subsequent model evaluation.

---

## 🧹 Data Preprocessing

A column-based preprocessing pipeline was implemented to process numerical and categorical features separately.

### Numerical Features

- `age`
- `trestbps`
- `chol`
- `thalach`
- `oldpeak`

Numerical features were standardized to reduce the influence of differences in measurement scales, particularly for distance-based and margin-based classifiers.

### Categorical Features

- `sex`
- `cp`
- `fbs`
- `restecg`
- `exang`
- `slope`
- `ca`
- `thal`

Categorical features were transformed into numerical representations suitable for machine learning algorithms.

Missing-value handling was incorporated into the preprocessing pipeline.

The preprocessing pipeline was fitted within the training and cross-validation process to reduce the risk of data leakage.

---

## 🤖 Machine Learning Algorithms

Six supervised classification algorithms were implemented and evaluated.

| Algorithm | Learning Approach |
|---|---|
| Logistic Regression | Linear probabilistic classification |
| K-Nearest Neighbors (KNN) | Distance-based classification |
| Decision Tree | Tree-based classification |
| Random Forest | Ensemble learning |
| Support Vector Machine (SVM) | Margin-based classification |
| Gaussian Naive Bayes | Probabilistic classification |

All classifiers were evaluated using consistent data partitions and preprocessing procedures to support a systematic comparison.

---

## 🔧 Hyperparameter Optimization

GridSearchCV was used to evaluate predefined hyperparameter combinations through stratified five-fold cross-validation.

The primary optimization metric was the mean cross-validation F1-score.

### Optimized Model Configurations

| Algorithm | Selected Hyperparameters |
|---|---|
| Logistic Regression | `C=10` |
| KNN | `n_neighbors=7`, `p=1`, `weights='distance'` |
| Decision Tree | `criterion='entropy'`, `max_depth=3`, `min_samples_leaf=4`, `min_samples_split=2` |
| Random Forest | `n_estimators=300`, `max_features='log2'`, `max_depth=None`, `min_samples_leaf=1`, `min_samples_split=2` |
| SVM | `C=1`, `kernel='linear'` |
| Gaussian Naive Bayes | `var_smoothing=1e-7` |

---

## 📏 Evaluation Metrics

The following metrics were used to evaluate classification performance:

- **Accuracy:** Proportion of correctly classified observations.
- **Precision:** Proportion of predicted positive cases that are actually positive.
- **Recall:** Proportion of actual positive cases correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ability of the classifier to distinguish between classes across different decision thresholds.
- **Cross-Validation Standard Deviation:** Variation in F1-scores across validation folds.

The mean cross-validation F1-score was used as the primary model selection criterion.

---

## 📈 Experimental Results

### 1. Optimized Cross-Validation Performance

| Rank | Algorithm | Mean CV F1-Score | Standard Deviation |
|---:|---|---:|---:|
| 1 | **Logistic Regression** | **0.8363** | **0.0127** |
| 2 | KNN | 0.8306 | 0.0454 |
| 3 | Random Forest | 0.8035 | 0.0305 |
| 4 | SVM | 0.8025 | 0.0309 |
| 5 | Naive Bayes | 0.7832 | 0.0146 |
| 6 | Decision Tree | 0.7464 | 0.0527 |

Logistic Regression achieved the highest mean cross-validation F1-score and the lowest standard deviation among the six optimized classifiers.

### 2. Hold-Out Test Performance

| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8689 | 0.8333 | 0.8929 | 0.8621 | **0.9632** |
| KNN | **0.8852** | **0.8621** | 0.8929 | **0.8772** | 0.9459 |
| Random Forest | 0.8689 | 0.8125 | **0.9286** | 0.8667 | 0.9486 |
| SVM | 0.8525 | 0.7879 | **0.9286** | 0.8525 | 0.9610 |
| Decision Tree | 0.8033 | 0.7667 | 0.8214 | 0.7931 | 0.8339 |
| Naive Bayes | 0.7705 | 0.6944 | 0.8929 | 0.7812 | 0.8247 |

### Performance Highlights

| Evaluation Criterion | Best Model | Score |
|---|---|---:|
| Mean Cross-Validation F1 | Logistic Regression | 0.8363 |
| Lowest CV Standard Deviation | Logistic Regression | 0.0127 |
| Test Accuracy | KNN | 88.52% |
| Test Precision | KNN | 86.21% |
| Test Recall | Random Forest / SVM | 92.86% |
| Test F1-Score | KNN | 0.8772 |
| Test ROC-AUC | Logistic Regression | 0.9632 |

---

## 🏆 Final Model Selection

**Logistic Regression** was selected as the final model according to the predefined mean cross-validation F1-score criterion.

Although KNN achieved the highest accuracy and F1-score on the hold-out test dataset, Logistic Regression demonstrated more consistent cross-validation performance.

### Selected Model Performance

| Metric | Result |
|---|---:|
| Model | Logistic Regression |
| Regularization Parameter | C = 10 |
| Mean CV F1-Score | 0.8363 |
| CV Standard Deviation | 0.0127 |
| Test Accuracy | 86.89% |
| Test Precision | 83.33% |
| Test Recall | 89.29% |
| Test F1-Score | 0.8621 |
| Test ROC-AUC | 0.9632 |
| Correct Predictions | 53 out of 61 |

### Confusion Matrix

| Actual / Predicted | No Heart Disease | Heart Disease |
|---|---:|---:|
| No Heart Disease | 28 (TN) | 5 (FP) |
| Heart Disease | 3 (FN) | 25 (TP) |

The selected model correctly classified 53 of the 61 hold-out test observations.

The experiment does not assign clinical costs to false-positive or false-negative errors.

---

## 🧠 Model Interpretability

Permutation feature importance was applied to evaluate how individual features influence the predictive performance of the fitted classifiers.

The aggregate analysis identified the following features among the most influential predictors:

1. Chest pain type (`cp`)
2. Number of major vessels (`ca`)
3. Thallium stress test result (`thal`)
4. Exercise-induced ST depression (`oldpeak`)
5. Exercise-induced angina (`exang`)
6. ST segment slope (`slope`)

The Logistic Regression model also identified `ca` and `cp` among its most influential features.

Feature importance reflects model dependence under the evaluated experimental conditions and should not be interpreted as evidence of medical causality.

---

## 💡 Key Findings

- Logistic Regression achieved the highest mean cross-validation F1-score of 0.8363.
- KNN achieved the highest hold-out test accuracy of 88.52% and F1-score of 0.8772.
- Logistic Regression achieved the highest ROC-AUC of 0.9632.
- Random Forest and SVM achieved the highest recall of 92.86%.
- Logistic Regression demonstrated the lowest variation in cross-validation F1-scores.
- Chest pain type and the number of major vessels were among the most influential predictors.
- Model rankings differed depending on the evaluation metric and validation strategy.
- Selecting a classifier based solely on accuracy may overlook other important aspects of predictive performance.

---

## 📂 Repository Structure

```text
Heart-Disease-Prediction-ML/
│
├── data/
│   └── heart_disease.csv
│
├── notebooks/
│   └── ML_Algo_Comparison.ipynb
│
├── results/
│   ├── baseline_cv_results.csv
│   └── baseline_test_results.csv
│
├── docs/
│   ├── Project_Report.pdf
│   ├── Project_Presentation.pptx
│   └── Heart_Disease_IEEE_Research_Paper.pdf
│
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/sibamsen/Heart-Disease-Prediction-ML.git
cd Heart-Disease-Prediction-ML
```

### 2. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```bash
venv\Scripts\activate
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter joblib
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Run the Project

Open:

```text
notebooks/ML_Algo_Comparison.ipynb
```

Execute the notebook cells sequentially.

Ensure that the dataset path in the notebook points to:

```text
../data/heart_disease.csv
```

The notebook contains the machine learning implementation and experimental analysis.

---

## 📄 Research Manuscript

The experimental methodology, results, discussion, limitations, and future research directions are documented in an IEEE-style research manuscript.

**Title:** A Comparative Evaluation of Machine Learning Classifiers for Binary Heart Disease Prediction

**Author:** Sibam Sen

**Institution:** Department of Artificial Intelligence, Amity University Uttar Pradesh, Noida, India

📖 [Read the Research Manuscript](docs/Heart_Disease_IEEE_Research_Paper.pdf)

📑 [Project Report](docs/Project_Report.pdf)

📊 [Project Presentation](docs/Project_Presentation.pptx)

---

## ⚠️ Project Limitations

- The dataset contains only 303 observations.
- The experiment uses a single stratified 80:20 train-test partition.
- Hyperparameter optimization and cross-validation use the same underlying training dataset.
- Binary target conversion removes distinctions between disease severity levels.
- External and temporal validation were not performed.
- Probability calibration and subgroup fairness were not evaluated.
- Feature importance values depend on the fitted model and evaluation dataset.
- The reported results do not establish clinical reliability.

---

## 🔮 Future Scope

Potential extensions of this project include:

- Repeated stratified cross-validation.
- Nested cross-validation for more robust performance estimation.
- Evaluation using larger and independent datasets.
- Confidence intervals and bootstrap-based uncertainty estimation.
- Probability calibration analysis.
- Decision-threshold optimization.
- Multiclass prediction of disease severity.
- Subgroup performance and fairness analysis.
- Advanced model interpretability using SHAP and LIME.
- Development of an interactive educational prediction dashboard.
- Deployment of a demonstration API using FastAPI.

---

## 📚 References

1. A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, "Heart Disease," UCI Machine Learning Repository, 1989. [DOI](https://doi.org/10.24432/C52P4X)

2. R. Detrano et al., "International application of a new probability algorithm for the diagnosis of coronary artery disease," The American Journal of Cardiology, vol. 64, no. 5, pp. 304–310, 1989.

3. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.

4. L. Breiman, "Random forests," Machine Learning, vol. 45, pp. 5–32, 2001. [DOI](https://doi.org/10.1023/A:1010933404324)

5. T. Fawcett, "An introduction to ROC analysis," Pattern Recognition Letters, vol. 27, no. 8, pp. 861–874, 2006. [DOI](https://doi.org/10.1016/j.patrec.2005.10.010)

---

## 🙏 Acknowledgments

Acknowledgment is extended to the UCI Machine Learning Repository for providing access to the Heart Disease dataset and to the developers of the open-source Python scientific computing and machine learning libraries used in this project.

---

## ⚕️ Medical Disclaimer

This project is intended exclusively for educational, experimental, and research purposes.

The developed machine learning models are not clinically validated and must not be used for medical diagnosis, treatment recommendations, or clinical decision-making.

---

## 👨‍💻 Author

**Sibam Sen**

- M.Tech in Artificial Intelligence — Amity University, Noida
- B.Tech in Electronics and Communication Engineering — NERIST
- Interests: Artificial Intelligence, Machine Learning, Data Science and Software Development

[![GitHub](https://img.shields.io/badge/GitHub-sibamsen-181717?style=for-the-badge&logo=github)](https://github.com/sibamsen)

---

⭐ If you find this project useful, consider giving the repository a star.
