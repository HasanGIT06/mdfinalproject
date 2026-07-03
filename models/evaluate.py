from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, classification_report)

class Evaluator:

    def evaluate(self, y_true, y_pred):

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="weighted"),
            "recall": recall_score(y_true, y_pred, average="weighted"),
            "f1_score": f1_score(y_true, y_pred, average="weighted")
        }

        print("\nClassification Report")
        print(classification_report(y_true, y_pred))

        return metrics