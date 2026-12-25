# 🔮 The Algorithm Oracle

**Can a machine learning model predict which algorithm will win on a dataset, before any of them is trained?**

Most projects apply several algorithms to one dataset. This project turns that around: each row of my dataset is itself a whole dataset, and the label is the algorithm that won on it. This idea is called **meta-learning**.

![Race winners](results/race_winners.png)

## How it works

1. **Race.** Seven algorithms compete on 145 public datasets from [PMLB](https://github.com/EpistasisLab/pmlb), using 5-fold cross-validation.
2. **Describe.** Each dataset becomes one row of 16 facts, such as rows, columns, class balance, outliers and how far apart the classes are.
3. **Predict.** The same seven algorithms are trained on this table to predict the winner.
4. **Play.** In the app, a human and the Oracle both guess the winner, then the race runs live.

**Algorithms:** KNN, Naive Bayes, Logistic Regression, Decision Tree, Random Forest, SVM, ANN (one hidden layer of 50 neurons).

## Results

Average of 5 rounds of 5-fold testing on datasets the Oracle had not seen:

| Method | Names the exact winner | Pick within 1 point of the winner | Average points lost |
|---|---|---|---|
| **Oracle (Logistic Regression)** | **34.2%** | **52.7%** | **3.48** |
| Oracle (SVM) | 29.5% | 50.6% | 3.35 |
| Rule: always pick the best algorithm on average | 24.8% | 46.9% | 3.95 |
| Rule: random guess | 12.1% | 26.1% | 7.84 |

All methods are in [results/oracle_vs_rules.csv](results/oracle_vs_rules.csv).

![Points lost](results/points_lost.png)

### What I learned

- **No algorithm wins everywhere.** Random Forest won most often, but only 36 of 145 races.
- **The Oracle did better than the simple rule, but this is not proven.** It named the winner 9.4 percentage points more often (95% range: -0.2 to +19.3). The range includes zero, so luck is possible.
- **Many races are nearly tied.** In 47% of them the winner led by less than 1 point.
- **More confident picks were right more often:** 28% when confidence was below 40%, and 42% when it was above 60%.

## Keeping the test fair

- PMLB contains related versions of the same data. They are grouped into families, and a family is never split between training and testing.
- The score is balanced accuracy, so a model cannot look good by always predicting the biggest class.
- The Oracle is compared with simple rules, not only with random guessing.

## Limits

- 145 datasets is a small training table.
- All algorithms use fixed settings. Tuning could change some winners.
- Datasets above 1,500 rows are sampled down to 1,500.
- Text categories are turned into number codes, which can hurt algorithms such as KNN and SVM.
- Seven Oracles were compared on the same tests, so the best one's score may be slightly optimistic.

## Run it

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python 2_train_oracle.py          # results and charts
streamlit run app.py              # Human vs Oracle
```

The finished race table is included. To rebuild it, run `python 1_build_dataset.py` (needs internet).

## Files

| File | Purpose |
|---|---|
| `oracle_utils.py` | Loading data, the 7 algorithms, the race and the dataset facts |
| `1_build_dataset.py` | Runs all races and creates the table |
| `2_train_oracle.py` | Trains and tests the Oracle, draws the charts |
| `app.py` | Human vs Oracle demo |
| `data/meta_dataset.csv` | The dataset made in this project |

## Credits

Data: Penn Machine Learning Benchmarks (PMLB), Romano et al., 2021. Built with scikit-learn and Streamlit, with help from Claude (AI) for code and documentation.

**Team:** Zohaib Alam, Bakhtawar Ali , Zainab Noor ,  BS Artificial Intelligence
