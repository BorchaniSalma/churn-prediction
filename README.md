# Predict Customer Churn

[![tests](https://github.com/BorchaniSalma/churn-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/BorchaniSalma/churn-prediction/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![pylint 9.8/10](https://img.shields.io/badge/pylint-9.8%2F10-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

This project predicts which credit-card customers of a bank are likely to churn (close their account). It is a refactor of an exploratory notebook into a tested, logged and lint-clean Python library.

I built it for the **Predict Customer Churn** project of Udacity's Machine Learning DevOps Engineer Nanodegree. The focus is clean-code practice: PEP 8, pylint, modular functions, logging and tests.

## Architecture

```mermaid
flowchart LR
    csv[(data/bank_data.csv<br/>10,127 customers)] --> imp[import_data]
    imp --> eda[perform_eda]
    eda -->|images/eda/*.png| edaimg[EDA plots]
    eda --> fe["perform_feature_engineering<br/>encoder_helper: churn rate per category<br/>70/30 split, 19 features"]
    fe --> train[train_models]
    train --> rf["Random forest<br/>GridSearchCV, 5-fold"]
    train --> lr[Logistic regression]
    rf & lr --> out["models/*.pkl<br/>images/results/*.png"]
```

## Features

- **EDA:** plots of the churn and customer-age distributions, marital status, total transaction count, and a correlation heatmap, saved to `images/eda/`.
- **Feature engineering:** target encoding of the 5 categorical columns (gender, education, marital status, income, card category) as their churn rate, giving 19 model features.
- **Models:** a random forest tuned with `GridSearchCV` (number of trees, depth, criterion) and a logistic-regression baseline. Both are saved with `joblib`.
- **Evaluation:** classification reports, ROC curves and random-forest feature importances, saved as images.
- **Tests and logging:** pytest tests for every library function, logged to `logs/churn_library.log`. Each test runs in a temporary folder, so the committed results are never overwritten.
- **CI:** GitHub Actions runs pylint (fails under 9/10) and pytest on every push and pull request.

## Tech stack

Python 3.11 · pandas · scikit-learn · matplotlib / seaborn · joblib · pytest · pylint · GitHub Actions

## Results

These are the results of the committed run, on 3,039 test customers (496 of them churned):

| Model | Test accuracy | Churn precision | Churn recall | Churn F1 | ROC AUC |
|---|---|---|---|---|---|
| Random forest | 0.96 | 0.93 | 0.80 | 0.86 | 0.99 |
| Logistic regression | 0.88 | 0.71 | 0.45 | 0.55 | 0.89 |

**ROC curves**

![ROC curves](images/results/roc_curve_result.png)

**Random forest feature importance:** the total transaction amount and the total transaction count are the strongest predictors of churn.

![Feature importance](images/results/feature_importances.png)

The full classification reports are in [`images/results/rf_results.png`](images/results/rf_results.png) and [`images/results/logistic_results.png`](images/results/logistic_results.png). The EDA plots are in [`images/eda/`](images/eda/).

## How to run

```bash
git clone https://github.com/BorchaniSalma/churn-prediction.git
cd churn-prediction
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python churn_library.py     # EDA, training and evaluation; writes images/ and models/
pytest                      # tests; the log is written to logs/churn_library.log
pylint churn_library.py churn_script_logging_and_tests.py
```

The full grid search in `churn_library.py` takes a few minutes. The tests use a small grid, so they finish in seconds.

The committed `models/*.pkl` files were saved with an older scikit-learn version. Run `python churn_library.py` to recreate them with the pinned versions. The notebook (`churn_notebook.ipynb`) also needs `shap`.

## Project structure

```
├── churn_library.py                    # the library: EDA, features, training, reports
├── churn_script_logging_and_tests.py   # pytest tests with logging
├── churn_notebook.ipynb                # original exploratory notebook
├── Guide.ipynb                         # Udacity project guide
├── data/bank_data.csv
├── images/
│   ├── eda/                            # EDA plots
│   └── results/                        # ROC curves, reports, feature importance
├── models/                             # rfc_model.pkl, logistic_model.pkl
├── requirements.txt
└── .github/workflows/tests.yml
```

## What I'd do next

- Replace the hand-written target encoding with a scikit-learn `Pipeline` that is fitted on the training split only. The churn rates are currently computed on the full dataset before the split, so some test information leaks into training.
- Tune the classification threshold for churn recall, which matters more than accuracy for a retention campaign.
- Add SHAP explanations to the library (they are currently only in the notebook).

## Credits

This is a project of Udacity's **Machine Learning DevOps Engineer** Nanodegree. Udacity provided the notebook, the project guide and the dataset.

## License

[MIT](LICENSE)
