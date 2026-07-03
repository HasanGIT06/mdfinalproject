from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler

class Preprocessor:

    def __init__(self):
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.scaler = RobustScaler()
        self.target = ["Age","Monthly_Inhand_Salary", "Delay_from_due_date","Changed_Credit_Limit","Credit_Mix","Outstanding_Debt","Credit_History_Age","Payment_of_Min_Amount","Monthly_Balance"]
        self.num_cols = [
            "Age",
            "Monthly_Inhand_Salary",
            "Delay_from_due_date",
            "Changed_Credit_Limit",
            "Outstanding_Debt",
            "Credit_History_Age",
            "Monthly_Balance"
        ]

        self.cat_cols = [
            "Credit_Mix",
            "Payment_of_Min_Amount"
        ]

    def preprocess(self, df):
        X = df[self.target]
        y = df["Credit_Score"]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        X_train[self.num_cols] = self.num_imputer.fit_transform(X_train[self.num_cols])
        X_test[self.num_cols] = self.num_imputer.transform(X_test[self.num_cols])

        X_train[self.cat_cols] = self.cat_imputer.fit_transform(X_train[self.cat_cols])
        X_test[self.cat_cols] = self.cat_imputer.transform(X_test[self.cat_cols])

        X_train[self.num_cols] = self.scaler.fit_transform(X_train[self.num_cols])
        X_test[self.num_cols] = self.scaler.transform(X_test[self.num_cols])
        return X_train, X_test, y_train, y_test
    
    def transform(self, df):
        X = df[self.target].copy()
        X[self.num_cols] = self.num_imputer.transform(X[self.num_cols])
        X[self.cat_cols] = self.cat_imputer.transform(X[self.cat_cols])
        X[self.num_cols] = self.scaler.transform(X[self.num_cols])
        return X