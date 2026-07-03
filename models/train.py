import joblib
import os

class Trainer:

    def __init__(self, model):
        self.model = model

    def train(self, X_train, y_train):
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X_test)
        return None

    def save_model(self, path):
        os.makedirs("artifacts", exist_ok=True)
        joblib.dump(self.model, path)