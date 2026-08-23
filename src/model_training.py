import os
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


class ModelTraining:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.models_path = os.path.join(
            self.artifacts_path,
            "trained_models.pkl"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def get_models(self):

        models = {

            "Logistic Regression":
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                ),

            "Decision Tree":
                DecisionTreeClassifier(
                    random_state=42
                ),

            "Random Forest":
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42
                ),

            "KNN":
                KNeighborsClassifier(
                    n_neighbors=5
                ),

            "SVM":
                SVC(
                    probability=True,
                    random_state=42
                )
        }

        return models

    def train_models(
        self,
        X_train,
        y_train
    ):

        print("\n" + "=" * 60)
        print("MODEL TRAINING STARTED")
        print("=" * 60)

        models = self.get_models()

        trained_models = {}

        # =====================================================
        # Train Each Model
        # =====================================================

        for name, model in models.items():

            print(
                f"\nTraining: {name}"
            )

            model.fit(
                X_train,
                y_train
            )

            trained_models[name] = model

            print(
                f"{name} training completed"
            )

        # =====================================================
        # Save Trained Models
        # =====================================================

        joblib.dump(
            trained_models,
            self.models_path
        )

        print(
            "\nTrained Models Saved:",
            self.models_path
        )

        print("\n" + "=" * 60)
        print("MODEL TRAINING COMPLETED")
        print("=" * 60)

        return trained_models