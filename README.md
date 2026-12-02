# Personal Loan Acceptance Prediction (AllLife Bank)

<a href="https://colab.research.google.com/github/jaimeal931/Personalloanproject/blob/main/Personal_Loan_Project.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

Decision tree classification model that predicts which of a bank's deposit customers will accept a personal loan, identifies the attributes that drive the purchase, and defines the segments worth prioritizing in marketing campaigns.

## Table of contents

- [Business context](#business-context)
- [Data](#data)
- [Methodology](#methodology)
- [Exploratory analysis findings](#exploratory-analysis-findings)
- [Model results](#model-results)
- [Final model](#final-model)
- [Segments to prioritize](#segments-to-prioritize)
- [How to run the project](#how-to-run-the-project)
- [Limitations and next steps](#limitations-and-next-steps)
- [Tech stack](#tech-stack)
- [Author](#author)

## Business context

AllLife Bank is a US bank with a growing customer base. Most of its customers are liability customers (depositors), and very few are also asset customers (borrowers). The bank wants to convert depositors into personal loan customers, while retaining them as depositors, to grow its interest income.

Last year's campaign reached a conversion rate above 9%. The marketing department wants to repeat it with better targeting, and for that it needs to:

1. Predict whether a liability customer will accept a personal loan.
2. Understand which customer attributes weigh most in the decision.
3. Identify the segments with the highest probability of purchase.

## Data

The dataset (`Loan_Modelling.csv`) contains 5,000 customers and 14 variables, with no missing values. The target variable is imbalanced: only 9.6% of customers (480) accepted the loan in the previous campaign.

| Variable | Description |
|---|---|
| `ID` | Customer ID |
| `Age` | Age in completed years |
| `Experience` | Years of professional experience |
| `Income` | Annual income (thousand USD) |
| `ZIPCode` | Home address ZIP code |
| `Family` | Family size |
| `CCAvg` | Average monthly credit card spending (thousand USD) |
| `Education` | Education level. 1: undergraduate, 2: graduate, 3: advanced or professional |
| `Mortgage` | Value of house mortgage, if any (thousand USD) |
| `Personal_Loan` | Target variable. Did the customer accept the loan in the last campaign? (0: no, 1: yes) |
| `Securities_Account` | Does the customer have a securities account with the bank? (0: no, 1: yes) |
| `CD_Account` | Does the customer have a certificate of deposit (CD) account with the bank? (0: no, 1: yes) |
| `Online` | Does the customer use internet banking? (0: no, 1: yes) |
| `CreditCard` | Does the customer use a credit card issued by another bank? (0: no, 1: yes) |

> The data file is not included in this repository. See [How to run the project](#how-to-run-the-project).

## Methodology

1. **Data review**: data types, missing values, and descriptive statistics.
2. **Exploratory data analysis (EDA)**: mortgage distribution, correlations with the target variable, and acceptance rate by age and education level.
3. **Preprocessing**: age groups, education level indicators, one-hot encoding, and a stratified 70/30 split (3,500 training customers and 1,500 test customers).
4. **Evaluation criterion**: **recall** is the priority. A false negative is a real buyer the bank never contacts (a lost sale), which costs more than a false positive (a marketing contact that does not convert).
5. **Modeling**: four decision trees built with scikit-learn.
   - Default tree.
   - Tree with `class_weight="balanced"` to offset the class imbalance.
   - Pre-pruned tree (search over `max_depth`, `max_leaf_nodes`, and `min_samples_split`).
   - Post-pruned tree (cost-complexity pruning, `ccp_alpha`).
6. **Comparison and selection** of the final model.

## Exploratory analysis findings

- **Income is the strongest signal.** Its correlation with loan acceptance is 0.50. Credit card spending (0.37) and holding a certificate of deposit (0.32) follow.
- **Education matters.** Customers with a graduate or advanced degree accept the loan about 13% of the time, compared with about 4% for undergraduates.
- **Age does not discriminate.** Every age group accepts between 9% and 10% of the time.
- **Mortgage is heavily skewed.** More than half of the customers have no mortgage, the average is 56 thousand USD, and outliers reach 635 thousand USD.
- **Credit cards from other banks.** 1,470 customers (29.4%) use a credit card from another bank, with no meaningful relationship to loan acceptance.
- **Age and experience** are almost perfectly correlated (0.99), so they carry redundant information.

## Model results

Performance on the test set (1,500 customers, 144 actual buyers):

| Model | Accuracy | Recall | Precision | F1 |
|---|---|---|---|---|
| Default tree | 0.983 | 0.951 | 0.884 | 0.916 |
| Tree with class weights | 0.981 | 0.903 | 0.903 | 0.903 |
| **Pre-pruned tree (selected)** | **0.948** | **0.993** | **0.650** | **0.786** |
| Post-pruned tree | 0.943 | 1.000 | 0.629 | 0.772 |

The first two trees memorize the training data (all their training metrics are 1.0) and lose recall on the test set. The pruned trees generalize better on the metric that matters: their recall is practically the same on training and test data.

## Final model

The **pre-pruned tree** was selected (`max_depth=5`, `max_leaf_nodes=50`, `min_samples_split=50`, `class_weight="balanced"`).

- **Test recall of 0.993**: it detects 143 of the 144 actual buyers and misses only one.
- **Precision of 0.65**: out of every 100 customers the model flags as buyers, 65 accept the loan. On the test set this means 77 contacts that do not convert, an acceptable cost compared with losing buyers.
- **Simple and interpretable**: with five levels of depth, its rules can be explained to the marketing team.

In practice, the model flags about 15% of the base (220 of 1,500 customers), and that group contains 99% of the buyers.

**Feature importance**

| Variable | Importance |
|---|---|
| `Income` | 0.661 |
| `Family` | 0.139 |
| `Education` | 0.096 |
| `CCAvg` | 0.095 |
| All other variables | less than 0.01 combined |

## Segments to prioritize

The rules of the final tree, read on the training data, point to three conclusions for the campaign:

| Segment | Customers | Accepted | Rate |
|---|---|---|---|
| Income above 92.5 thousand USD and graduate or advanced degree | 367 | 257 | 70% |
| Income above 92.5 thousand USD, undergraduate, and family of 3 or more | 72 | 55 | 76% |
| Income up to 92.5 thousand USD | 2,554 | 18 | 0.7% |

- **High priority**: customers with annual income above 92.5 thousand USD and a graduate or advanced degree. Above 116.5 thousand USD, all 215 customers in this group accepted the loan.
- **High priority**: customers with income above 92.5 thousand USD, an undergraduate degree, and a family of three or more.
- **Low priority**: customers with income up to 92.5 thousand USD. The few buyers in this group spend more than 2.95 thousand USD per month on credit cards, so that is the only subgroup worth contacting.

## How to run the project

**Option 1: Google Colab**

1. Open the notebook with the "Open in Colab" button at the top of this README.
2. Upload `Loan_Modelling.csv` to your Google Drive.
3. Update the path in the cell that loads the data so it points to your file:

```python
df = pd.read_csv('/content/drive/MyDrive/PythonCourse/Loan_Modelling.csv')
```

4. Run all cells in order.

**Option 2: local environment**

```bash
git clone https://github.com/jaimeal931/Personalloanproject.git
cd Personalloanproject
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Personal_Loan_Project.ipynb
```

When running locally, remove the cell that mounts Google Drive and change the `pd.read_csv` path to the location of your copy of `Loan_Modelling.csv`.

## Limitations and next steps

- **Hyperparameters were selected on the test set.** Pre-pruning and post-pruning were chosen by comparing test recall, so the reported metrics may be optimistic. The next step is to hold out a validation set or use cross-validation, and keep the test set for the final evaluation only.
- **`ZIPCode` stayed in the model as a numeric variable.** Its importance is close to zero, but it should be dropped or grouped by region.
- **`Experience` has negative values** (minimum of -3) that were not corrected.
- **Only decision trees were tested.** It is worth comparing against Random Forest and Gradient Boosting, and tuning the decision threshold to balance recall and precision based on the real cost of each contact.

## Tech stack

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, and Google Colab.

## Author

**Jaime Anguiano Leal** ([@jaimeal931](https://github.com/jaimeal931))
