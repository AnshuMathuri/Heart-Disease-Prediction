import os
import pandas as pd
import numpy as np


class DataCleaning:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.train_output_path = os.path.join(
            self.artifacts_path,
            "cleaned_train.csv"
        )

        self.test_output_path = os.path.join(
            self.artifacts_path,
            "cleaned_test.csv"
        )

        self.report_path = os.path.join(
            self.artifacts_path,
            "cleaned_report.txt"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def clean_data(
        self,
        X_train,
        X_test
    ):

        print("\n" + "=" * 60)
        print("DATA CLEANING STARTED")
        print("=" * 60)

        # =====================================================
        # Make copies
        # =====================================================

        X_train = X_train.copy()
        X_test = X_test.copy()

        # =====================================================
        # 1. HANDLE INVALID VALUES
        # =====================================================

        # RestingBP = 0 is invalid

        X_train["RestingBP"] = (
            X_train["RestingBP"]
            .replace(0, np.nan)
        )

        X_test["RestingBP"] = (
            X_test["RestingBP"]
            .replace(0, np.nan)
        )

        # Cholesterol = 0 is invalid

        X_train["Cholesterol"] = (
            X_train["Cholesterol"]
            .replace(0, np.nan)
        )

        X_test["Cholesterol"] = (
            X_test["Cholesterol"]
            .replace(0, np.nan)
        )

        print(
            "\nInvalid values converted to NaN"
        )

        # =====================================================
        # 2. CHECK MISSING VALUES
        # =====================================================

        print(
            "\nMissing Values Before Handling:"
        )

        print("\nTRAIN:")
        print(
            X_train.isnull().sum()
        )

        print("\nTEST:")
        print(
            X_test.isnull().sum()
        )

        # =====================================================
        # 3. NUMERICAL NULL HANDLING
        # =====================================================

        numerical_columns = [
            "Age",
            "RestingBP",
            "Cholesterol",
            "FastingBS",
            "MaxHR",
            "Oldpeak"
        ]

        for column in numerical_columns:

            # Learn median from TRAIN only
            median_value = (
                X_train[column].median()
            )

            # Fill train
            X_train[column] = (
                X_train[column]
                .fillna(median_value)
            )

            # Same value applied to test
            X_test[column] = (
                X_test[column]
                .fillna(median_value)
            )

        # =====================================================
        # 4. CATEGORICAL NULL HANDLING
        # =====================================================

        categorical_columns = [
            "Sex",
            "ChestPainType",
            "RestingECG",
            "ExerciseAngina",
            "ST_Slope"
        ]

        for column in categorical_columns:

            # Learn mode from TRAIN only
            mode_value = (
                X_train[column]
                .mode()[0]
            )

            # Fill train
            X_train[column] = (
                X_train[column]
                .fillna(mode_value)
            )

            # Same value applied to test
            X_test[column] = (
                X_test[column]
                .fillna(mode_value)
            )

        # =====================================================
        # 5. FINAL NULL CHECK
        # =====================================================

        print(
            "\nMissing Values After Handling:"
        )

        print("\nTRAIN:")
        print(
            X_train.isnull().sum()
        )

        print("\nTEST:")
        print(
            X_test.isnull().sum()
        )

        # =====================================================
        # 6. SAVE CLEANED DATA
        # =====================================================

        X_train.to_csv(
            self.train_output_path,
            index=False
        )

        X_test.to_csv(
            self.test_output_path,
            index=False
        )

        print(
            "\nCleaned Train Data Saved:",
            self.train_output_path
        )

        print(
            "Cleaned Test Data Saved:",
            self.test_output_path
        )

        # =====================================================
        # 7. REPORT
        # =====================================================

        with open(
            self.report_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "DATA CLEANING REPORT\n"
            )

            f.write(
                "=" * 60 + "\n\n"
            )

            f.write(
                "Missing values handled using:\n"
            )

            f.write(
                "Numerical → Median\n"
            )

            f.write(
                "Categorical → Most Frequent\n\n"
            )

            f.write(
                "Final Train Missing Values:\n"
            )

            f.write(
                str(
                    X_train.isnull().sum()
                )
            )

            f.write(
                "\n\nFinal Test Missing Values:\n"
            )

            f.write(
                str(
                    X_test.isnull().sum()
                )
            )

        print(
            "\nData Cleaning Report Saved:",
            self.report_path
        )

        print(
            "\nDATA CLEANING COMPLETED"
        )

        print("=" * 60)

        return X_train, X_test