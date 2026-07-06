# CreditWise Loan System 💳📊

An end-to-end Machine Learning pipeline to predict loan approval status based on applicant demographics, financial history, and loan characteristics.

This project implements data preprocessing, exploratory data analysis (EDA), feature engineering, and model training to identify creditworthy applicants, thereby mitigating the risk of default while streamlining the approval process.

---

## 📂 Project Structure

```
Minor_Project_CreditWise_Loan_System/
├── CreditWise_Load_System.ipynb  # Jupyter Notebook containing the main ML pipeline
├── loan_approval_data.csv        # Dataset containing applicant information
└── README.md                     # Project documentation (this file)
```

---

## 📊 Dataset Overview

The dataset (`loan_approval_data.csv`) contains historical data of loan applicants with **20 columns** covering demographic, financial, and credit history details:

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| **Applicant_ID** | Numerical | Unique identifier for each applicant |
| **Applicant_Income** | Numerical | Monthly income of the primary applicant |
| **Coapplicant_Income** | Numerical | Monthly income of the co-applicant |
| **Employment_Status** | Categorical | Employment type (`Salaried`, `Self-Employed`, etc.) |
| **Age** | Numerical | Age of the applicant |
| **Marital_Status** | Categorical | Marital status (`Married`, `Single`) |
| **Dependents** | Numerical | Number of dependents |
| **Credit_Score** | Numerical | Credit score of the applicant (range: 300–850) |
| **Existing_Loans** | Numerical | Number of active loans |
| **DTI_Ratio** | Numerical | Debt-to-Income ratio |
| **Savings** | Numerical | Total savings of the applicant |
| **Collateral_Value** | Numerical | Value of assets pledged as collateral |
| **Loan_Amount** | Numerical | Amount of loan requested |
| **Loan_Term** | Numerical | Term of the loan (in months) |
| **Loan_Purpose** | Categorical | Purpose of the loan (`Home`, `Education`, `Personal`, etc.) |
| **Property_Area** | Categorical | Area of the property (`Urban`, `Semi-Urban`, `Rural`) |
| **Education_Level** | Categorical | Education qualification (`Graduate`, `Not Graduate`) |
| **Gender** | Categorical | Gender of the applicant (`Male`, `Female`) |
| **Employer_Category** | Categorical | Employer sector (`Private`, `Government`, etc.) |
| **Loan_Approved** | Categorical (Target) | Loan approval decision (`Yes`, `No`) |

---

## 🛠️ Machine Learning Pipeline

### 1. Data Cleaning & Imputation
* **Numerical Features**: Missing values are imputed with the **mean** value using Scikit-Learn's `SimpleImputer`.
* **Categorical Features**: Missing values are imputed with the **most frequent** (mode) value.

### 2. Exploratory Data Analysis (EDA)
* Analyzed relationships between independent features and the target variable (`Loan_Approved`).
* Visualized outliers in numerical features (like `Applicant_Income` and `Credit_Score`) via box plots.
* Investigated distributions of key metrics, such as credit scores, for approved vs. rejected loans.

### 3. Feature Encoding & Scaling
* **Label Encoding**: Applied to binary/ordinal columns (`Education_Level` and `Loan_Approved`).
* **One-Hot Encoding**: Applied to multi-class categorical columns, dropping the first category to avoid multicollinearity.
* **Standardization**: Scaled numerical features using `StandardScaler` to ensure zero mean and unit variance.

### 4. Model Training & Evaluation
We trained and evaluated three classification models:
* **Logistic Regression**
* **K-Nearest Neighbors (KNN)** ($k=5$)
* **Naive Bayes** (Gaussian NB)

### 5. Feature Engineering
To capture potential non-linear relationships, two quadratic features were engineered:
* $\text{DTI\_Ratio\_sq} = (\text{DTI\_Ratio})^2$
* $\text{Credit\_Score\_sq} = (\text{Credit\_Score})^2$

The original `DTI_Ratio` and `Credit_Score` columns were then dropped to avoid redundancy.

---

## 📈 Model Performance Comparison

The performance of the models was evaluated before and after feature engineering on a test set (20% of the data):

### Before Feature Engineering
| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 86.50% | 78.33% | 77.05% | 77.69% |
| **Naive Bayes** | 86.50% | 80.36% | 73.77% | 76.92% |
| **KNN (k=5)** | 76.00% | 62.75% | 52.46% | 57.14% |

### After Feature Engineering (Engineered $DTI^2$ & $CreditScore^2$)
| Model | Accuracy | Precision | Recall | F1-Score | Change in F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** 🏆 | **87.50%** | **79.03%** | **80.33%** | **79.67%** | **+1.98%** 📈 |
| **Naive Bayes** | 86.50% | 78.33% | 77.05% | 77.69% | +0.77% |
| **KNN (k=5)** | 75.50% | 62.00% | 50.82% | 55.86% | -1.28% |

> [!NOTE]
> **Logistic Regression** with engineered features emerged as the best model, achieving the highest accuracy (**87.5%**) and F1-score (**79.67%**). Feature engineering successfully enhanced its recall from **77.05%** to **80.33%**, showing a better ability to identify approved loans correctly.

---

## 🚀 How to Run

### Prerequisites
Ensure you have Python 3 and Jupyter Notebook installed, along with the required libraries. You can install the dependencies using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Steps to Run
1. Clone this repository or download the project files.
2. Open your terminal/command prompt and navigate to the project directory:
   ```bash
   cd Minor_Project_CreditWise_Loan_System
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook
   ```
4. Open `CreditWise_Load_System.ipynb` and run all cells to reproduce the analysis, feature engineering, and model training processes.
