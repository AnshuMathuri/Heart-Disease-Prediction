import os
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


class ModelEvaluation:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.results_path = os.path.join(
            self.artifacts_path,
            "model_evaluation_results.csv"
        )

        self.report_path = os.path.join(
            self.artifacts_path,
            "model_evaluation_report.txt"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def evaluate_models(
        self,
        trained_models,
        X_test,
        y_test
    ):

        print("\n" + "=" * 60)
        print("MODEL EVALUATION STARTED")
        print("=" * 60)

        results = []

        with open(
            self.report_path,
            "w"
        ) as report:

            report.write(
                "MODEL EVALUATION REPORT\n"
            )

            report.write(
                "=" * 60 + "\n\n"
            )

            # =================================================
            # Evaluate Every Trained Model
            # =================================================

            for name, model in trained_models.items():

                print(
                    f"\nEvaluating: {name}"
                )

                # =================================================
                # Prediction
                # =================================================

                y_pred = model.predict(
                    X_test
                )

                # =================================================
                # Accuracy
                # =================================================

                accuracy = accuracy_score(
                    y_test,
                    y_pred
                )

                # =================================================
                # Precision
                # =================================================

                precision = precision_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )

                # =================================================
                # Recall
                # =================================================

                recall = recall_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )

                # =================================================
                # F1 Score
                # =================================================

                f1 = f1_score(
                    y_test,
                    y_pred,
                    zero_division=0
                )

                # =================================================
                # ROC-AUC
                # =================================================

                roc_auc = None

                if hasattr(
                    model,
                    "predict_proba"
                ):

                    y_probability = (
                        model.predict_proba(
                            X_test
                        )[:, 1]
                    )

                    roc_auc = roc_auc_score(
                        y_test,
                        y_probability
                    )

                # =================================================
                # Confusion Matrix
                # =================================================

                cm = confusion_matrix(
                    y_test,
                    y_pred
                )

                # =================================================
                # Classification Report
                # =================================================

                class_report = (
                    classification_report(
                        y_test,
                        y_pred,
                        zero_division=0
                    )
                )

                # =================================================
                # Print Results
                # =================================================

                print(
                    f"Accuracy  : {accuracy:.4f}"
                )

                print(
                    f"Precision : {precision:.4f}"
                )

                print(
                    f"Recall    : {recall:.4f}"
                )

                print(
                    f"F1 Score  : {f1:.4f}"
                )

                if roc_auc is not None:

                    print(
                        f"ROC-AUC   : {roc_auc:.4f}"
                    )

                print(
                    "\nConfusion Matrix:"
                )

                print(cm)

                # =================================================
                # Save Results
                # =================================================

                results.append(
                    {
                        "Model": name,
                        "Accuracy": accuracy,
                        "Precision": precision,
                        "Recall": recall,
                        "F1 Score": f1,
                        "ROC AUC": roc_auc
                    }
                )

                # =================================================
                # Write Report
                # =================================================

                report.write(
                    f"MODEL: {name}\n"
                )

                report.write(
                    "-" * 60 + "\n"
                )

                report.write(
                    f"Accuracy  : {accuracy:.4f}\n"
                )

                report.write(
                    f"Precision : {precision:.4f}\n"
                )

                report.write(
                    f"Recall    : {recall:.4f}\n"
                )

                report.write(
                    f"F1 Score  : {f1:.4f}\n"
                )

                report.write(
                    f"ROC-AUC   : {roc_auc}\n\n"
                )

                report.write(
                    "Confusion Matrix:\n"
                )

                report.write(
                    str(cm)
                )

                report.write(
                    "\n\nClassification Report:\n"
                )

                report.write(
                    class_report
                )

                report.write(
                    "\n\n"
                )

        # =====================================================
        # Results DataFrame
        # =====================================================

        results_df = pd.DataFrame(
            results
        )

        # =====================================================
        # Save CSV
        # =====================================================

        results_df.to_csv(
            self.results_path,
            index=False
        )

        print(
            "\nEvaluation Results Saved:",
            self.results_path
        )

        print(
            "Evaluation Report Saved:",
            self.report_path
        )

        print("\n" + "=" * 60)
        print("MODEL EVALUATION COMPLETED")
        print("=" * 60)

        return results_df