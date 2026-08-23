import os
import numpy as np
import pandas as pd


class FeatureEngineering:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.train_output_path = os.path.join(
            self.artifacts_path,
            "feature_engineered_train.csv"
        )

        self.test_output_path = os.path.join(
            self.artifacts_path,
            "feature_engineered_test.csv"
        )

        self.train_report_path = os.path.join(
            self.artifacts_path,
            "feature_engineering_train_report.txt"
        )

        self.test_report_path = os.path.join(
            self.artifacts_path,
            "feature_engineering_test_report.txt"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    # =========================================================
    # FEATURE ENGINEERING
    # =========================================================

    def feature(
        self,
        data,
        data_type
    ):

        data = data.copy()

        print("\n" + "=" * 60)
        print(
            f"FEATURE ENGINEERING STARTED - {data_type.upper()}"
        )
        print("=" * 60)

        # =====================================================
        # 1. AGE GROUP
        # =====================================================

        data["Age Group"] = np.select(
            [
                data["Age"] < 40,
                data["Age"].between(40, 59),
                data["Age"] >= 60
            ],
            [
                "Young",
                "Middle",
                "Senior"
            ],
            default="Unknown"
        )

        # =====================================================
        # 2. BLOOD PRESSURE CATEGORY
        # =====================================================

        data["BP_Category"] = np.select(
            [
                data["RestingBP"] < 90,
                data["RestingBP"].between(90, 119),
                data["RestingBP"].between(120, 129),
                data["RestingBP"] >= 130
            ],
            [
                "Low",
                "Normal",
                "Elevated",
                "High"
            ],
            default="Unknown"
        )

        # =====================================================
        # 3. CHOLESTEROL CATEGORY
        # =====================================================

        data["Cholesterol_Category"] = np.select(
            [
                data["Cholesterol"] < 200,
                data["Cholesterol"].between(200, 239),
                data["Cholesterol"] >= 240
            ],
            [
                "Normal",
                "BorderLine",
                "High"
            ],
            default="Unknown"
        )

        # =====================================================
        # 4. MAX HEART RATE / AGE RATIO
        # =====================================================

        data["MaxHR_Age_Ratio"] = (
            data["MaxHR"] /
            data["Age"]
        )

        print("\nNew Features Created:")

        print("1. Age Group")
        print("2. BP_Category")
        print("3. Cholesterol_Category")
        print("4. MaxHR_Age_Ratio")

        print(
            "\nNew Shape:",
            data.shape
        )

        # =====================================================
        # SAVE TRAIN / TEST
        # =====================================================

        if data_type.lower() == "train":

            output_path = (
                self.train_output_path
            )

            report_path = (
                self.train_report_path
            )

        elif data_type.lower() == "test":

            output_path = (
                self.test_output_path
            )

            report_path = (
                self.test_report_path
            )

        else:

            raise ValueError(
                "data_type must be 'train' or 'test'"
            )

        # =====================================================
        # SAVE DATA
        # =====================================================

        data.to_csv(
            output_path,
            index=False
        )

        print(
            "\nFeature Engineered Data Saved:",
            output_path
        )

        # =====================================================
        # SAVE REPORT
        # =====================================================

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "FEATURE ENGINEERING REPORT\n"
            )

            f.write(
                "=" * 60 + "\n\n"
            )

            f.write(
                f"Data Type: {data_type}\n\n"
            )

            f.write(
                f"Final Shape: {data.shape}\n\n"
            )

            f.write(
                "Created Features:\n"
            )

            f.write(
                "1. Age Group\n"
            )

            f.write(
                "2. BP_Category\n"
            )

            f.write(
                "3. Cholesterol_Category\n"
            )

            f.write(
                "4. MaxHR_Age_Ratio\n\n"
            )

            f.write(
                "Final Columns:\n"
            )

            for column in data.columns:

                f.write(
                    f"{column}\n"
                )

        print(
            "Feature Engineering Report Saved:",
            report_path
        )

        print(
            "\nFEATURE ENGINEERING COMPLETED"
        )

        print("=" * 60)

        return data