import os
import joblib


class ModelSelection:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.best_model_path = os.path.join(
            self.artifacts_path,
            "best_model.pkl"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def select_best_model(
        self,
        trained_models,
        evaluation_results
    ):

        print("\n" + "=" * 60)
        print("MODEL SELECTION STARTED")
        print("=" * 60)

        # =====================================================
        # Check Results
        # =====================================================

        if evaluation_results.empty:

            raise ValueError(
                "Evaluation results are empty."
            )

        # =====================================================
        # Select Best Model
        # =====================================================
        # F1 Score is used as the primary metric

        best_index = evaluation_results[
            "F1 Score"
        ].idxmax()

        best_model_name = evaluation_results.loc[
            best_index,
            "Model"
        ]

        # =====================================================
        # Get Best Model
        # =====================================================

        if best_model_name not in trained_models:

            raise ValueError(
                f"{best_model_name} not found "
                "in trained models."
            )

        best_model = trained_models[
            best_model_name
        ]

        # =====================================================
        # Get Metrics
        # =====================================================

        best_accuracy = evaluation_results.loc[
            best_index,
            "Accuracy"
        ]

        best_precision = evaluation_results.loc[
            best_index,
            "Precision"
        ]

        best_recall = evaluation_results.loc[
            best_index,
            "Recall"
        ]

        best_f1 = evaluation_results.loc[
            best_index,
            "F1 Score"
        ]

        best_roc_auc = evaluation_results.loc[
            best_index,
            "ROC AUC"
        ]

        # =====================================================
        # Display
        # =====================================================

        print(
            "\nBest Model:",
            best_model_name
        )

        print(
            f"Accuracy  : {best_accuracy:.4f}"
        )

        print(
            f"Precision : {best_precision:.4f}"
        )

        print(
            f"Recall    : {best_recall:.4f}"
        )

        print(
            f"F1 Score  : {best_f1:.4f}"
        )

        if best_roc_auc is not None:

            print(
                f"ROC-AUC   : {best_roc_auc:.4f}"
            )

        # =====================================================
        # Save Best Model
        # =====================================================

        joblib.dump(
            best_model,
            self.best_model_path
        )

        print(
            "\nBest Model Saved:",
            self.best_model_path
        )

        print(
            "\nMODEL SELECTION COMPLETED"
        )

        print("=" * 60)

        return (
            best_model_name,
            best_model
        )