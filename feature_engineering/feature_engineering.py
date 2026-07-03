import pandas as pd
import numpy as np

def feature_engineering(df):
    """Apply comprehensive feature engineering"""
    df = df.copy()
    
    cols = ["Annual_Income", "Outstanding_Debt", 'Num_of_Loan', 'Age', "Num_of_Delayed_Payment"]

    for col in cols:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace("_", "", regex=False),
            errors="coerce"
        )

    df.loc[(df["Age"] < 0) | (df["Age"] > 100), "Age"] = np.nan

    df['Changed_Credit_Limit']= df["Changed_Credit_Limit"].replace("_", 0)
    df['Changed_Credit_Limit'] = pd.to_numeric(df['Changed_Credit_Limit'])

    mapping = {'Bad': 1, 'Standard': 2, 'Good': 3, '_': 0  }
    df['Credit_Mix'] = df['Credit_Mix'].map(mapping)

    years = df["Credit_History_Age"].str.extract(r"(\d+)\s+Years")[0].astype(float)
    months = df["Credit_History_Age"].str.extract(r"(\d+)\s+Months")[0].astype(float)
    df["Credit_History_Age"] = years * 12 + months

    df["Type_of_Loan"] = (df["Type_of_Loan"].fillna("Not Specified").str.replace(" and ", ", ", regex=False))
    df["Type_of_Loan"] = df["Type_of_Loan"].apply(lambda x: list(set(loan.strip() for loan in x.split(",") if loan.strip() != "")))

    df["Payment_of_Min_Amount"] = df["Payment_of_Min_Amount"].replace("NM", "No")
    df['Payment_of_Min_Amount'] = df['Payment_of_Min_Amount'].map({'Yes':1, 'No': 0})

    df["Amount_invested_monthly"] = df["Amount_invested_monthly"].replace('__10000__', 0.0)
    df['Amount_invested_monthly'] = pd.to_numeric(df['Amount_invested_monthly'])

    print(df.columns.tolist())
    if "Credit_Score" in df.columns:
        df["Credit_Score"] = df["Credit_Score"].map({"Poor": 0, "Standard": 1, "Good": 2})

    df["Spend_Level"] = df["Payment_Behaviour"].str.extract(r'^(Low|High)')
    df["Payment_Size"] = df["Payment_Behaviour"].str.extract(r'(Small|Medium|Large)')
    df["Spend_Level"] = df["Spend_Level"].map({'Low': 0, 'High': 1})
    df["Payment_Size"] = df["Payment_Size"].map({'Small': 0, 'Medium': 1, 'Large': 2})

    df = df.drop(columns=["Payment_Behaviour"])
    df['Num_of_Loan']= df["Num_of_Loan"].replace(-100, 0)
    
    return df

if __name__ == "__main__":
    feature_engineering(None)