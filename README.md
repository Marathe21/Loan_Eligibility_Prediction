# Loan Approval Prediction

A small desktop application that estimates whether a loan application is likely to be approved. It trains a logistic regression model from the included labeled dataset and lets you enter an applicant's details in a Tkinter form.

## Features

- Trains a logistic regression classifier when the application starts.
- Fills missing numeric and categorical values through a scikit-learn preprocessing pipeline.
- Scales numeric values and one-hot encodes categorical values.
- Accepts applicant, co-applicant, loan, credit history, and property area details.
- Reports the predicted class as likely approved or likely not approved.
- Validates numeric entries and provides Reset and Exit controls.

## Project files

| File | Purpose |
| --- | --- |
| `LoanPrediction.py` | Tkinter application and model training/prediction code |
| `OriginalDataset.csv` | Labeled source data used to train the model; includes `Loan_Status` |
| `Dataset.csv` | Processed data included in the repository; it has no target column and is not used by the application |
| `requirements.txt` | Python package dependencies |

The model uses these applicant features: gender, marital status, number of dependents, education, self-employment, applicant income, co-applicant income, loan amount, loan term, credit history, and property area. `Loan_ID` is not used as a model feature.

## Requirements

- Python 3.9 or newer
- Tkinter for the graphical interface (optional; without it the app runs in the terminal)
- Packages listed in `requirements.txt`

## Setup

Open a terminal in the project directory and create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Build and run

There is no separate compilation step for this Python project. Installing the dependencies prepares the application. From the project directory, launch the GUI with:

```bash
python LoanPrediction.py
```

The application reads `OriginalDataset.csv` from the same directory and trains the model in memory. If Tkinter is installed, it opens the graphical input form. Otherwise, it collects the same details in the terminal. Enter non-negative numeric values and select from the listed categorical choices.

To check that the Python file parses without opening the GUI:

```bash
python -m py_compile LoanPrediction.py
```

## Input guidance

- **Loan amount** is entered in rupees. The app converts it to thousands to match the training dataset.
- **Loan term** is in months.
- **Credit history** uses `1` for a positive history and `0` otherwise.
- **Dependents** accepts `0`, `1`, `2`, or `3+`.
- All other categorical fields use the choices shown in the form.

## Model and data notes

The application loads `OriginalDataset.csv`, separates `Loan_Status` from the applicant features, imputes missing values, encodes categories, scales numeric columns, and fits logistic regression. Since training happens at startup, the model is not saved to disk. The included `Dataset.csv` is a preprocessed feature-only file and cannot train this classifier on its own because it does not include the approval label.

The training data is a small historical sample. The project does not perform a current validation study, fairness assessment, probability calibration, or production monitoring. Treat output as a demonstration of a basic classification workflow.

## Troubleshooting

- **`Training data not found`**: run the script from the project checkout and confirm `OriginalDataset.csv` is present beside `LoanPrediction.py`.
- **Need the graphical interface on Debian/Ubuntu**: install Tkinter with `sudo apt install python3-tk`. Without Tkinter, the application automatically uses terminal prompts.
- **Dependency import errors**: activate the virtual environment and run `python -m pip install -r requirements.txt` again.

## License

No license is currently specified. Add a `LICENSE` file before redistributing the project under particular reuse terms.
