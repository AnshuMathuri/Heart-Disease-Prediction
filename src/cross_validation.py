import os
import pandas as pd

from sklearn.model_selection import cross_val_score


class CrossValidation:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.results_path = os.path.join(
            self.artifacts_path,
            "cross_validation_results.csv"
        )

        self.report_path = os.path.join(
            self.artifacts_path,
            "cross_validation_report.txt"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def validate_models(
        self,
        trained_models,
        X_train,
        y_train
    ):

        print("\n" + "=" * 60)
        print("CROSS VALIDATION STARTED")
        print("=" * 60)

        results = []

        with open(
            self.report_path,
            "w"
        ) as report:

            report.write(
                "CROSS VALIDATION REPORT\n"
            )

            report.write(
                "=" * 60 + "\n\n"
            )

            # =================================================
            # Evaluate Each Model
            # =================================================

            for name, model in trained_models.items():

                print(
                    f"\nCross Validating: {name}"
                )

                # =================================================
                # 5-Fold Cross Validation
                # =================================================

                scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="f1"
                )

                mean_score = scores.mean()

                std_score = scores.std()

                # =================================================
                # Print Results
                # =================================================

                print(
                    "Fold Scores:",
                    scores
                )

                print(
                    f"Mean F1 Score: {mean_score:.4f}"
                )

                print(
                    f"Standard Deviation: {std_score:.4f}"
                )

                # =================================================
                # Store Results
                # =================================================

                results.append(
                    {
                        "Model": name,
                        "Fold 1": scores[0],
                        "Fold 2": scores[1],
                        "Fold 3": scores[2],
                        "Fold 4": scores[3],
                        "Fold 5": scores[4],
                        "Mean F1 Score": mean_score,
                        "Standard Deviation": std_score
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
                    f"Fold Scores: {scores}\n"
                )

                report.write(
                    f"Mean F1 Score: "
                    f"{mean_score:.4f}\n"
                )

                report.write(
                    f"Standard Deviation: "
                    f"{std_score:.4f}\n\n"
                )

        # =====================================================
        # Results DataFrame
        # =====================================================

        results_df = pd.DataFrame(
            results
        )

        # =====================================================
        # Save Results
        # =====================================================

        results_df.to_csv(
            self.results_path,
            index=False
        )

        print(
            "\nCV Results Saved:",
            self.results_path
        )

        print(
            "CV Report Saved:",
            self.report_path
        )

        print("\n" + "=" * 60)
        print("CROSS VALIDATION COMPLETED")
        print("=" * 60)

        return results_df