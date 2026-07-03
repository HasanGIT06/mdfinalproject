import streamlit as st
import boto3
import json

REGION = "us-east-1"
ENDPOINT_NAME = "credit-score-endpoint"

def main():
    st.title("Credit Score Detector")
    
    age             = st.number_input("Age", 18, 100, 30)
    occupation      = st.selectbox("Occupation", ["Accountant","Architect","Developer","Doctor","Engineer","Entrepreneur","Journalist","Lawyer","Manager","Mechanic","Media_Manager","Musician","Scientist","Teacher","Writer"])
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
    payment_behaviour = st.selectbox("Payment Behaviour", ["High_spent_Small_value_payments", "High_spent_Medium_value_payments", "High_spent_Large_value_payments", "Low_spent_Small_value_payments", "Low_spent_Medium_value_payments", "Low_spent_Large_value_payments"])
    
    loan_options = ["Auto Loan", "Credit-Builder Loan", "Debt Consolidation Loan", "Home Equity Loan", "Mortgage Loan", "Not Specified", "Payday Loan", "Personal Loan", "Student Loan"]
    loans = st.multiselect("Type of Loan", loan_options)
    type_of_loan = "Not Specified" if not loans else (loans[0] if len(loans) == 1 else ", ".join(loans))
    
    monthly_balance = st.number_input("Monthly Balance", value=300.0)

    if st.button("Make Prediction"):
        payload = {
            "instances": [
                {
                    "Age": int(age), "Occupation": occupation, "Annual_Income": float(annual_income),
                    "Monthly_Inhand_Salary": float(monthly_salary), "Num_Bank_Accounts": int(num_bank),
                    "Num_Credit_Card": int(num_card), "Interest_Rate": float(interest),
                    "Num_of_Loan": int(num_loan), "Type_of_Loan": type_of_loan,
                    "Delay_from_due_date": int(delay), "Num_of_Delayed_Payment": int(delayed_payment),
                    "Changed_Credit_Limit": float(changed_limit), "Num_Credit_Inquiries": int(inquiries),
                    "Credit_Mix": credit_mix, "Outstanding_Debt": float(debt),
                    "Credit_Utilization_Ratio": float(utilization), "Credit_History_Age": history,
                    "Payment_of_Min_Amount": payment_min, "Total_EMI_per_month": float(emi),
                    "Amount_invested_monthly": float(invested), "Payment_Behaviour": payment_behaviour,
                    "Monthly_Balance": float(monthly_balance)
                }
            ]
        }
        
        result = make_prediction(payload)
        
        if result is not None:
            pred_class = result["predictions"][0] 
            if pred_class == 1:
                st.success("Predicted Credit Score: Standard")
            elif pred_class == 2:
                st.success("Predicted Credit Score: Good")
            else:
                st.error("Predicted Credit Score: Poor")

def make_prediction(payload):
    try:
        runtime = boto3.client("sagemaker-runtime", region_name=REGION)
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload)
        )
        return json.loads(response["Body"].read().decode("utf-8"))
    except Exception as e:
        st.error(f"Error Connecting to SageMaker: {e}")
        return None

if __name__ == "__main__":
    main()