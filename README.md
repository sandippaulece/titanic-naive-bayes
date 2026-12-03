# Titanic Survival Prediction using Naive Bayes

A machine learning case study applying the **Gaussian Naive Bayes** classifier to predict passenger survival on the Titanic, using the [Kaggle Titanic dataset](https://www.kaggle.com/competitions/titanic).

---

## 📌 Objective

Apply probabilistic classification (Naive Bayes) to a real-world dataset and evaluate model performance using standard metrics.

---

## 📂 Project Structure

```
titanic-naive-bayes/
│
├── Titanic_Naive_Bayes_Case_Study.ipynb   # Main Jupyter Notebook
├── train.csv                              # Training dataset
├── test.csv                               # Test dataset
├── gender_submission.csv                  # Sample submission file
└── README.md
```

---

## 🔧 Steps Performed

1. **Data Import & Exploration**
   - Loaded `train.csv` (891 rows × 12 columns)
   - Inspected data types, shape, and missing values
   - Explored survival rates by Sex, Pclass, and Embarked

2. **Data Cleaning & Preprocessing**
   - Dropped high-missingness columns: `Cabin` (77.10% missing), `PassengerId`, `Name`, `Ticket`
   - Imputed `Age` (19.87% missing) with **median = 28.0**
   - Imputed `Embarked` (2 missing) with **mode = 'S'**
   - Encoded `Sex`: male → 0, female → 1
   - One-hot encoded `Embarked` (drop_first=True → `Embarked_Q`, `Embarked_S`)

3. **Train-Test Split**
   - 80/20 stratified split (`random_state=42`)
   - Training: 712 samples | Test: 179 samples

4. **Naive Bayes Classifier**
   - Used `sklearn.naive_bayes.GaussianNB`
   - Features: `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked_Q`, `Embarked_S`

5. **Model Evaluation**
   - Accuracy, Confusion Matrix, Classification Report
   - ROC-AUC Score & ROC Curve
   - 5-Fold Cross-Validation

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Test Accuracy | **78.21%** |
| ROC-AUC | **0.8075** |
| CV Mean Accuracy | **77.79% ± 3.46%** |

**Confusion Matrix:**
```
[[92  18]
 [21  48]]
```

---

## 💡 Key Insights

- **Sex** is the strongest predictor — females survived at 74.2% vs 18.9% for males
- **Pclass** strongly correlates with survival: 1st class (62.9%), 2nd (47.3%), 3rd (24.2%)
- **Fare** is higher on average for survivors (₹48.6 vs ₹21.4)
- GaussianNB assumes feature independence — correlated features (Pclass & Fare) limit accuracy

---

## 🚀 How to Run

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/titanic-naive-bayes.git
cd titanic-naive-bayes

# Install dependencies
pip install numpy pandas matplotlib seaborn scikit-learn

# Launch Jupyter
jupyter notebook Titanic_Naive_Bayes_Case_Study.ipynb
```

Or open directly in **[Google Colab](https://colab.research.google.com/drive/1SITUC596jWIr2bhsrFHucxjw3tY24y5O?usp=sharing)**.

---

## 🛠️ Dependencies

| Library | Version |
|---------|---------|
| Python | 3.x |
| NumPy | ≥ 1.21 |
| Pandas | ≥ 1.3 |
| Scikit-learn | ≥ 1.0 |
| Matplotlib | ≥ 3.4 |
| Seaborn | ≥ 0.11 |

Install all at once:
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

---

## 📚 References

- [Kaggle: Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)
- [Scikit-learn GaussianNB Documentation](https://scikit-learn.org/stable/modules/naive_bayes.html)
- Module 22 – Naive Bayes (Course Material)

---

## 👤 Author

**Sandip Paul**
