from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import streamlit as st
import joblib
import pandas as pd
from feature_engineering.feature_engineering import feature_engineering

model  = joblib.load(Path(__file__).parent.parent/"artifacts/best_model.pkl")
preprocessor = joblib.load("artifacts/preprocessor.pkl")

def main():
    st.title("Credit Score Detector")
    age             = st.number_input("Age", 18, 100, 30)
    occupation      = st.selectbox(
                        "Occupation",
                        [
                            "Accountant","Architect","Developer","Doctor","Engineer",
                            "Entrepreneur","Journalist","Lawyer","Manager",
                            "Mechanic","Media_Manager","Musician",
                            "Scientist","Teacher","Writer"
                        ]
                    )
    annual_income   = st.number_input("Annual Income", value=50000.0)
    monthly_salary  = st.number_input("Monthly Inhand Salary", value=4000.0)
    num_bank        = st.number_input("Number of Bank Accounts", 0, 20, 2)
    num_card        = st.number_input("Number of Credit Cards", 0, 20, 2)
    interest        = st.number_input("Interest Rate", value=10.0)
    num_loan        = st.number_input("Number of Loans", 0, 20, 1)
    delay           = st.number_input("Delay From Due Date", 0, 100, 5)
    delayed_payment = st.number_input("Delayed Payment", 0, 100, 2)
    changed_limit   = st.number_input("Changed Credit Limit", value=5.0)
    inquiries       = st.number_input("Credit Inquiries", 0, 20, 2)
    credit_mix      = st.selectbox("Credit Mix", ["Good","Standard","Bad"])
    debt            = st.number_input("Outstanding Debt", value=500.0)
    utilization     = st.slider("Credit Utilization Ratio", 0.0, 100.0, 30.0)
    history         = st.text_input("Credit History", "9 Years and 8 Months")
    payment_min     = st.selectbox("Payment of Minimum Amount", ["Yes","No"])
    emi             = st.number_input("Total EMI per Month", value=50.0)
    invested        = st.number_input("Amount Invested Monthly", value=100.0)
    payment_behaviour = st.selectbox(
        "Payment Behaviour",
        [
            "High_spent_Small_value_payments",
            "High_spent_Medium_value_payments",
            "High_spent_Large_value_payments",
            "Low_spent_Small_value_payments",
            "Low_spent_Medium_value_payments",
            "Low_spent_Large_value_payments"
        ]
    )
    loan_options = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan", "Mortgage Loan", "Not Specified", "Payday Loan", "Personal Loan", "Student Loan"]
    loans           = st.multiselect("Type of Loan", loan_options)
    if len(loans) == 0:
        type_of_loan = "Not Specified"

    elif len(loans) == 1:
        type_of_loan = loans[0]

    elif len(loans) == 2:
        type_of_loan = f"{loans[0]}, and {loans[1]}"
    else:
        type_of_loan = ", ".join(loans[:-1]) + f", and {loans[-1]}"
    monthly_balance = st.number_input("Monthly Balance", value=300.0)

    if st.button("Make Prediction"):
        data = {
            "Age":[age], "Occupation":[occupation], "Annual_Income":[annual_income], "Monthly_Inhand_Salary":[monthly_salary], "Num_Bank_Accounts":[num_bank],
            "Num_Credit_Card":[num_card],"Interest_Rate":[interest], "Num_of_Loan":[num_loan], "Type_of_Loan": [type_of_loan], "Delay_from_due_date":[delay], "Num_of_Delayed_Payment":[delayed_payment],
            "Changed_Credit_Limit":[changed_limit], "Num_Credit_Inquiries":[inquiries], "Credit_Mix":[credit_mix], "Outstanding_Debt":[debt], "Credit_Utilization_Ratio":[utilization], "Credit_History_Age":[history],"Payment_of_Min_Amount":[payment_min], "Total_EMI_per_month":[emi],
            "Amount_invested_monthly":[invested], "Payment_Behaviour":[payment_behaviour], "Monthly_Balance":[monthly_balance]
        }
        df = pd.DataFrame(data)
        result = make_prediction(df)
        if(result == 1):
            st.success("Predicted Credit Score: Standard")
        elif(result == 2):
            st.success("Predicted Credit Score: Good")
        else:
            st.error("Predicted Credit Score: Poor")
        

def make_prediction(features):
    features = feature_engineering(features)
    X = preprocessor.transform(features)
    pred = model.predict(X)
    return pred[0]

if __name__ == "__main__":
    main()