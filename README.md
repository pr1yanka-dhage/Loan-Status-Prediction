# 🏦 Loan Approval Prediction using Support Vector Machine (SVM) 🤖📊

## 📌 Project Overview

This project demonstrates how to build a **machine learning model** that predicts whether a loan application will be **approved or rejected** based on applicant details. The model leverages a **Support Vector Machine (SVM)** classifier with a linear kernel for prediction. 🚀

The dataset consists of **614 entries** with information about applicants such as **income, education, marital status, dependents, loan amount, credit history, and property area**. After preprocessing, feature engineering, and visualization, the data is used to train and evaluate the model.

---

## 🛠️ Tech Stack

* **Python** 🐍
* **NumPy & Pandas** 📑 (data handling)
* **Matplotlib & Seaborn** 📊 (data visualization)
* **Scikit-Learn** 🤖 (machine learning)

---

## 📂 Dataset Details

* **Columns:** `Loan_ID`, `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed`, `ApplicantIncome`, `CoapplicantIncome`, `LoanAmount`, `Loan_Amount_Term`, `Credit_History`, `Property_Area`, `Loan_Status`
* **Target Variable:** `Loan_Status` (1 → Approved ✅, 0 → Not Approved ❌)
* **Shape:** (614, 13)

### Missing Values:

* `Gender`: 13
* `Married`: 3
* `Dependents`: 15
* `Self_Employed`: 32
* `LoanAmount`: 22
* `Loan_Amount_Term`: 14
* `Credit_History`: 50

✅ Missing values were handled by dropping incomplete rows.

---

## 🔎 Exploratory Data Analysis (EDA)

* Visualized the relationship between **Education vs Loan Status**, **Marital Status vs Loan Status**, **Gender vs Loan Status**, and **Self_Employed vs Loan Status** using count plots.
* Observed how categorical and numerical features affect loan approval rates.
* Processed `Dependents` column by replacing `3+` with `4` for clarity.

---

## ⚙️ Feature Engineering

* Converted categorical columns into **numerical values** for model training:

  * `Married`: {No → 0, Yes → 1}
  * `Gender`: {Male → 1, Female → 0}
  * `Self_Employed`: {No → 0, Yes → 1}
  * `Property_Area`: {Rural → 0, Semiurban → 1, Urban → 2}
  * `Education`: {Graduate → 1, Not Graduate → 0}
  * `Dependents`: {0 → 0, 1 → 1, 2 → 2, 4 → 4}

* **Data & Label Separation:**

  * **Features (X):** Applicant details (11 columns)
  * **Target (Y):** Loan Status (Approved/Not Approved)

---

## 🔀 Data Splitting

* **Train-Test Split:** 90% training, 10% testing
* **Stratified Sampling:** Ensures balanced class distribution

```python
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.1, stratify=Y, random_state=2)
```

---

## 🤖 Model Training

* Model used: **Support Vector Machine (SVM)** with **linear kernel**

```python
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)
```

---

## 📈 Model Evaluation

* **Training Accuracy:** 79.8% ✅
* **Testing Accuracy:** 83.3% ✅

The model demonstrates good performance and generalization, suitable for loan approval predictions.

---

## 🎨 Visualization

* Count plots used to visualize categorical features against loan approval outcomes.
* Helped identify key influencing factors such as **Education, Gender, and Property Area**.

---

## 🔮 Predictive System

* The model can predict loan approval for **new applicants**.

Example:

```python
X_new = np.array([[1, 0, 0, 0, 0, 2333, 1451.0, 102.0, 480.0, 0.0, 2]])
X_new = X_new.reshape(1, -1)
prediction = classifier.predict(X_new)
```

✅ Output: `0` → Loan not approved ❌

✅ Output: `1` → Loan approved ✅

---

## 🚀 Results

* The SVM model provides **reliable predictions** for loan approval.
* Accuracy score of **~83%** on test data.
* Feature engineering significantly improved model interpretability.

---

## 🏆 Key Takeaways

1. **SVM (linear kernel)** is effective for classification tasks like loan approval. ⚡
2. **Credit history & applicant income** strongly influence approval chances.
3. Visualization confirms patterns in categorical data affecting predictions.

---

## 📌 Future Improvements

* Handle missing values with **imputation** instead of dropping.
* Apply **feature scaling** for better SVM performance.
* Try advanced models like **Random Forest, XGBoost, or Neural Networks**.
* Deploy as a **web app** for real-time loan prediction.

---

## 👨‍💻 Author

Created with ❤️ and Python 🐍 to explore **machine learning in finance** and build a **practical loan approval prediction system**.

✨ Empowering smarter financial decisions with AI ✨
