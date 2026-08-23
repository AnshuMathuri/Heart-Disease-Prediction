import os
import numpy as np
import pandas as pd

from sklearn.feature_selection import f_classif
from sklearn.ensemble import RandomForestClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor


class FeatureSelection:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.report_path = os.path.join(
            self.artifacts_path,
            "feature_selection_report.txt"
        )

        self.selected_features_path = os.path.join(
            self.artifacts_path,
            "selected_features.csv"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def select_features(
        self,
        X_train,
        y_train,
        correlation_threshold=0.80,
        anova_pvalue=0.05,
        vif_threshold=10,
        importance_threshold=0.01
    ):

        print("\n" + "=" * 60)
        print("FEATURE SELECTION STARTED")
        print("=" * 60)

        data = X_train.copy()

        # =====================================================
        # NUMERICAL FEATURES
        # =====================================================

        numerical_columns = data.select_dtypes(
            include=np.number
        ).columns.tolist()

        # =====================================================
        # CATEGORICAL FEATURES
        # =====================================================

        categorical_columns = data.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        print("\nInitial Numerical Features:")
        print(numerical_columns)

        print("\nInitial Categorical Features:")
        print(categorical_columns)

        removed_features = []

        # =====================================================
        # 1. CORRELATION
        # =====================================================

        print("\n" + "-" * 60)
        print("1. CORRELATION ANALYSIS")
        print("-" * 60)

        if len(numerical_columns) > 1:

            correlation_matrix = data[
                numerical_columns
            ].corr().abs()

            upper_triangle = correlation_matrix.where(
                np.triu(
                    np.ones(
                        correlation_matrix.shape
                    ),
                    k=1
                ).astype(bool)
            )

            correlation_removed = []

            for column in upper_triangle.columns:

                if (
                    upper_triangle[column]
                    .max()
                    > correlation_threshold
                ):

                    correlation_removed.append(
                        column
                    )

            for feature in correlation_removed:

                if feature in numerical_columns:

                    numerical_columns.remove(
                        feature
                    )

                    removed_features.append(
                        feature
                    )

            print(
                "Removed:",
                correlation_removed
            )

        # =====================================================
        # 2. ANOVA
        # =====================================================

        print("\n" + "-" * 60)
        print("2. ANOVA FEATURE SELECTION")
        print("-" * 60)

        if len(numerical_columns) > 0:

            numerical_data = data[
                numerical_columns
            ].copy()

            numerical_data = numerical_data.fillna(
                numerical_data.median()
            )

            f_values, p_values = f_classif(
                numerical_data,
                y_train
            )

            anova_result = pd.DataFrame(
                {
                    "Feature": numerical_columns,
                    "F_Value": f_values,
                    "P_Value": p_values
                }
            )

            print(anova_result)

            anova_removed = anova_result[
                anova_result["P_Value"] > anova_pvalue
            ]["Feature"].tolist()

            for feature in anova_removed:

                if feature in numerical_columns:

                    numerical_columns.remove(
                        feature
                    )

                    removed_features.append(
                        feature
                    )

            print(
                "\nANOVA Removed:",
                anova_removed
            )

        # =====================================================
        # 3. VIF
        # =====================================================

        print("\n" + "-" * 60)
        print("3. VIF ANALYSIS")
        print("-" * 60)

        vif_removed = []

        while len(numerical_columns) > 1:

            vif_data = data[
                numerical_columns
            ].copy()

            vif_data = vif_data.fillna(
                vif_data.median()
            )

            vif_values = []

            for i in range(
                len(numerical_columns)
            ):

                try:

                    vif = variance_inflation_factor(
                        vif_data.values,
                        i
                    )

                except Exception:

                    vif = np.inf

                vif_values.append(vif)

            vif_result = pd.DataFrame(
                {
                    "Feature": numerical_columns,
                    "VIF": vif_values
                }
            )

            max_vif = vif_result["VIF"].max()

            if max_vif <= vif_threshold:

                break

            feature_to_remove = (
                vif_result
                .sort_values(
                    "VIF",
                    ascending=False
                )
                .iloc[0]["Feature"]
            )

            numerical_columns.remove(
                feature_to_remove
            )

            vif_removed.append(
                feature_to_remove
            )

            removed_features.append(
                feature_to_remove
            )

        print(
            "VIF Removed:",
            vif_removed
        )

        # =====================================================
        # 4. RANDOM FOREST FEATURE IMPORTANCE
        # =====================================================

        print("\n" + "-" * 60)
        print("4. RANDOM FOREST FEATURE IMPORTANCE")
        print("-" * 60)

        if len(numerical_columns) > 0:

            rf_data = data[
                numerical_columns
            ].copy()

            rf_data = rf_data.fillna(
                rf_data.median()
            )

            rf_model = RandomForestClassifier(
                n_estimators=200,
                random_state=42
            )

            rf_model.fit(
                rf_data,
                y_train
            )

            importance_result = pd.DataFrame(
                {
                    "Feature": numerical_columns,
                    "Importance":
                        rf_model.feature_importances_
                }
            )

            importance_result = (
                importance_result
                .sort_values(
                    "Importance",
                    ascending=False
                )
            )

            print(
                importance_result
            )

            importance_removed = (
                importance_result[
                    importance_result["Importance"]
                    < importance_threshold
                ]["Feature"].tolist()
            )

            for feature in importance_removed:

                if feature in numerical_columns:

                    numerical_columns.remove(
                        feature
                    )

                    removed_features.append(
                        feature
                    )

            print(
                "\nRandom Forest Removed:",
                importance_removed
            )

        # =====================================================
        # FINAL FEATURES
        # =====================================================

        selected_features = (
            numerical_columns
            + categorical_columns
        )

        selected_features = list(
            dict.fromkeys(
                selected_features
            )
        )

        # =====================================================
        # REMOVE DUPLICATES
        # =====================================================

        removed_features = list(
            dict.fromkeys(
                removed_features
            )
        )

        # =====================================================
        # FINAL DATA
        # =====================================================

        X_selected = data[
            selected_features
        ].copy()

        # =====================================================
        # SAVE SELECTED FEATURES
        # =====================================================

        pd.DataFrame(
            {
                "Selected_Feature":
                    selected_features
            }
        ).to_csv(
            self.selected_features_path,
            index=False
        )

        # =====================================================
        # SAVE REPORT
        # =====================================================

        with open(
            self.report_path,
            "w"
        ) as report:

            report.write(
                "FEATURE SELECTION REPORT\n"
            )

            report.write(
                "=" * 60 + "\n\n"
            )

            report.write(
                "Selected Features:\n"
            )

            for feature in selected_features:

                report.write(
                    f"- {feature}\n"
                )

            report.write(
                "\nRemoved Features:\n"
            )

            for feature in removed_features:

                report.write(
                    f"- {feature}\n"
                )

        print("\n" + "=" * 60)
        print("FINAL SELECTED FEATURES")
        print("=" * 60)

        for feature in selected_features:

            print(
                "-",
                feature
            )

        print(
            "\nFeature Selection Report:",
            self.report_path
        )

        print(
            "Selected Features Saved:",
            self.selected_features_path
        )

        print(
            "\nFEATURE SELECTION COMPLETED"
        )

        print("=" * 60)

        return (
            X_selected,
            selected_features
        )