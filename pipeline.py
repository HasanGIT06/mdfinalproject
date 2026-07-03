import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent 
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from feature_engineering.feature_engineering import feature_engineering
from data.ingest_data import ingest_data
from preprocessing.preprocessing import Preprocessor
from models.train import Trainer
from models.evaluate import Evaluator
from log import MLflowLogger
import mlflow
import joblib

mlflow.set_tracking_uri("sqlite:///../mlflow.db")
print("Tracking URI:", mlflow.get_tracking_uri())
mlflow.set_experiment("Credit Scoring")

def run_pipeline():
    print("=" * 50)
    print("Step 1: Data Ingestion")
    ingest_data()
    df = pd.read_csv("data/ingested/data_C.csv")
    
    print("Step 2: Feature Engineering")
    df = feature_engineering(df)
    
    print("\nStep 3: Preprocessing")
    preprocessor = Preprocessor()
    X_train, X_test, y_train, y_test = preprocessor.preprocess(df)

    print("\nStep 4: Training & Evaluation")
    models = [LogisticRegression(),
        RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_split=5, random_state=42),
        XGBClassifier(objective="multi:softmax", num_class=3, random_state=42, eval_metric="mlogloss")]

    evaluator = Evaluator()
    logger = MLflowLogger()
    best_accuracy = 0
    best_model = None
    for model in models:
        trainer = Trainer(model)
        trainer.train(X_train, y_train)
        y_pred = trainer.predict(X_test)
        metrics = evaluator.evaluate(y_test, y_pred)
        logger.log(trainer.model, metrics, X_train)
        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_model = trainer.model
    trainer = Trainer(best_model)
    trainer.save_model("artifacts/best_model.pkl")
    joblib.dump(preprocessor, "artifacts/preprocessor.pkl")
    print(f"Best Model : {type(best_model).__name__}")
    print(f"Accuracy   : {best_accuracy:.4f}")

    print("\nNext steps:")
    print("  Make the s3 bucket with:\n\n  aws s3 mb s3://leohasan-bucket --region us-east-1\n\n  and upload with:")
    print(f"\n  aws s3 cp artifacts/model.tar.gz s3://leohasan-bucket/churn/model.tar.gz\n")

if __name__ == "__main__":
    run_pipeline()