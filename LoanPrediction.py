"""Desktop loan approval predictor trained from OriginalDataset.csv."""

from pathlib import Path
import math
try:
    import tkinter as tk
    from tkinter import messagebox
except ModuleNotFoundError:
    tk = None
    messagebox = None

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "OriginalDataset.csv"
TARGET = "Loan_Status"
NUMERIC_FEATURES = [
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History",
]
CATEGORICAL_FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "Property_Area",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def train_model():
    """Load the included labeled data and fit a preprocessing/model pipeline."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Training data not found: {DATA_FILE.name}")

    data = pd.read_csv(DATA_FILE)
    required = set(FEATURES + [TARGET])
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    model.fit(data[FEATURES], data[TARGET].astype(str).str.strip())
    return model


def predict_applicant(model, values):
    applicant = pd.DataFrame([values], columns=FEATURES)
    return model.predict(applicant)[0]


def run_terminal_app(model):
    """Collect applicant details in a terminal when Tkinter is unavailable."""
    options = {
        "Gender": ["Male", "Female"], "Married": ["No", "Yes"],
        "Dependents": ["0", "1", "2", "3+"],
        "Education": ["Graduate", "Not Graduate"],
        "Self_Employed": ["No", "Yes"], "Credit_History": ["1", "0"],
        "Property_Area": ["Urban", "Semiurban", "Rural"],
    }
    labels = {
        "ApplicantIncome": "Applicant income", "CoapplicantIncome": "Co-applicant income",
        "LoanAmount": "Loan amount (₹)", "Loan_Amount_Term": "Loan term (months)",
        "Credit_History": "Credit history (1 = good)", "Gender": "Gender",
        "Married": "Marital status", "Dependents": "Dependents",
        "Education": "Education", "Self_Employed": "Self-employed",
        "Property_Area": "Property area",
    }
    print("\nLoan Approval Prediction — enter applicant details")
    values = {}
    for field in FEATURES:
        if field in options:
            choices = options[field]
            while True:
                value = input(f"{labels[field]} [{'/'.join(choices)}]: ").strip()
                if value in choices:
                    values[field] = value
                    break
                print("Please enter one of the listed choices.")
        else:
            while True:
                try:
                    value = float(input(f"{labels[field]}: ").strip())
                    if not math.isfinite(value) or value < 0:
                        raise ValueError
                    # The source dataset stores LoanAmount in thousands.
                    values[field] = value / 1000 if field == "LoanAmount" else value
                    break
                except ValueError:
                    print("Enter a finite, non-negative number.")
    result = predict_applicant(model, values)
    title = "Likely approved" if str(result).upper() == "Y" else "Likely not approved"
    print(f"\nThe model predicts: {title}.")


def main():
    try:
        model = train_model()
    except (OSError, ValueError) as error:
        if messagebox:
            messagebox.showerror("Unable to start", str(error))
        else:
            print(f"Unable to start: {error}")
        return

    if tk is None:
        print("Tkinter is unavailable; starting the terminal version instead.")
        run_terminal_app(model)
        return

    root = tk.Tk()
    root.title("Loan Approval Prediction")
    root.resizable(False, False)
    fields = {}

    tk.Label(root, text="Enter applicant details", font=("Arial", 16, "bold")).grid(
        row=0, column=0, columnspan=2, padx=16, pady=(16, 10), sticky="w"
    )

    options = {
        "Gender": ["Male", "Female"],
        "Married": ["No", "Yes"],
        "Dependents": ["0", "1", "2", "3+"],
        "Education": ["Graduate", "Not Graduate"],
        "Self_Employed": ["No", "Yes"],
        "Credit_History": ["1", "0"],
        "Property_Area": ["Urban", "Semiurban", "Rural"],
    }
    labels = {
        "ApplicantIncome": "Applicant income",
        "CoapplicantIncome": "Co-applicant income",
        "LoanAmount": "Loan amount (₹)",
        "Loan_Amount_Term": "Loan term (months)",
        "Credit_History": "Credit history (1 = good)",
        "Gender": "Gender", "Married": "Marital status",
        "Dependents": "Dependents", "Education": "Education",
        "Self_Employed": "Self-employed", "Property_Area": "Property area",
    }

    for row, field in enumerate(FEATURES, start=1):
        tk.Label(root, text=labels[field]).grid(row=row, column=0, padx=16, pady=4, sticky="w")
        if field in options:
            variable = tk.StringVar(value=options[field][0])
            widget = tk.OptionMenu(root, variable, *options[field])
            widget.config(width=22, anchor="w")
        else:
            variable = tk.StringVar()
            widget = tk.Entry(root, textvariable=variable, width=25)
        widget.grid(row=row, column=1, padx=16, pady=4, sticky="ew")
        fields[field] = variable

    def predict():
        try:
            values = {}
            for field in FEATURES:
                value = fields[field].get().strip()
                if field in NUMERIC_FEATURES:
                    number = float(value)
                    if not math.isfinite(number) or number < 0:
                        raise ValueError(f"{labels[field]} must be a finite, non-negative number.")
                    # The source dataset stores LoanAmount in thousands.
                    values[field] = number / 1000 if field == "LoanAmount" else number
                else:
                    values[field] = value
            prediction = predict_applicant(model, values)
            title = "Likely approved" if prediction.upper() == "Y" else "Likely not approved"
            messagebox.showinfo("Prediction", f"The model predicts: {title}.")
        except ValueError as error:
            messagebox.showerror("Check your entries", str(error) or "Enter valid numbers in all numeric fields.")

    def reset():
        for field, variable in fields.items():
            variable.set(options[field][0] if field in options else "")

    buttons = tk.Frame(root)
    buttons.grid(row=len(FEATURES) + 1, column=0, columnspan=2, pady=16)
    tk.Button(buttons, text="Predict", command=predict, width=12).pack(side="left", padx=5)
    tk.Button(buttons, text="Reset", command=reset, width=12).pack(side="left", padx=5)
    tk.Button(buttons, text="Exit", command=root.destroy, width=12).pack(side="left", padx=5)
    root.mainloop()


if __name__ == "__main__":
    main()
