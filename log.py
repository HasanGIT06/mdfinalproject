import mlflow
import mlflow.sklearn

class MLflowLogger:

    def log(self, model, metrics, X_train):
        print("Logging to MLflow...")
        with mlflow.start_run():
            mlflow.log_param("model", type(model).__name__)
            mlflow.log_params(model.get_params())
            mlflow.log_param("n_samples", len(X_train))
            mlflow.log_param("n_features", X_train.shape[1])
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, "model")