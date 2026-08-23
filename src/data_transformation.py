import os
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    OrdinalEncoder
)


class DataTransformation:

    def __init__(self):

        self.preprocessing_path = os.path.join(
            "artifacts",
            "preprocessor.pkl"
        )

        os.makedirs(
            "artifacts",
            exist_ok=True
        )

    # =========================================================
    # GET PREPROCESSOR
    # =========================================================

    def get_preprocessor(self, X_train):

        # =====================================================
        # Detect Columns Automatically
        # =====================================================

        numerical_columns = (
            X_train
            .select_dtypes(
                include=["int64", "float64"]
            )
            .columns
            .tolist()
        )

        categorical_columns = (
            X_train
            .select_dtypes(
                include=["object", "category"]
            )
            .columns
            .tolist()
        )

        # =====================================================
        # Nominal Columns
        # =====================================================

        nominal_columns = [
            column
            for column in [
                "Sex",
                "ChestPainType",
                "RestingECG",
                "ExerciseAngina"
            ]
            if column in categorical_columns
        ]

        # =====================================================
        # Ordinal Columns
        # =====================================================

        ordinal_columns = [
            column
            for column in [
                "Age Group",
                "BP_Category",
                "Cholesterol_Category",
                "ST_Slope"
            ]
            if column in categorical_columns
        ]

        # =====================================================
        # Print Columns
        # =====================================================

        print("\nNumerical Columns:")
        print(numerical_columns)

        print("\nNominal Columns:")
        print(nominal_columns)

        print("\nOrdinal Columns:")
        print(ordinal_columns)

        # =====================================================
        # Numerical Pipeline
        # =====================================================

        numerical_pipeline = Pipeline(
            steps=[
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        # =====================================================
        # Nominal Pipeline
        # =====================================================

        nominal_pipeline = Pipeline(
            steps=[
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]
        )

        # =====================================================
        # Ordinal Categories
        # =====================================================

        ordinal_categories = []

        ordinal_features = []

        for column in ordinal_columns:

            if column == "Age Group":

                ordinal_features.append(
                    column
                )

                ordinal_categories.append(
                    [
                        "Young",
                        "Middle",
                        "Senior"
                    ]
                )

            elif column == "BP_Category":

                ordinal_features.append(
                    column
                )

                ordinal_categories.append(
                    [
                        "Low",
                        "Normal",
                        "Elevated",
                        "High"
                    ]
                )

            elif column == "Cholesterol_Category":

                ordinal_features.append(
                    column
                )

                ordinal_categories.append(
                    [
                        "Normal",
                        "BorderLine",
                        "High"
                    ]
                )

            elif column == "ST_Slope":

                ordinal_features.append(
                    column
                )

                ordinal_categories.append(
                    [
                        "Down",
                        "Flat",
                        "Up"
                    ]
                )

        # =====================================================
        # Ordinal Pipeline
        # =====================================================

        ordinal_pipeline = Pipeline(
            steps=[
                (
                    "ordinal",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1
                    )
                )
            ]
        )

        # =====================================================
        # Column Transformer
        # =====================================================

        transformers = []

        if numerical_columns:

            transformers.append(
                (
                    "num",
                    numerical_pipeline,
                    numerical_columns
                )
            )

        if nominal_columns:

            transformers.append(
                (
                    "nominal",
                    nominal_pipeline,
                    nominal_columns
                )
            )

        if ordinal_features:

            transformers.append(
                (
                    "ordinal",
                    ordinal_pipeline,
                    ordinal_features
                )
            )

        preprocessor = ColumnTransformer(
            transformers=transformers
        )

        return preprocessor

    # =========================================================
    # INITIATE DATA TRANSFORMATION
    # =========================================================

    def initiate_data_transform(
        self,
        X_train,
        X_test
    ):

        print("\n" + "=" * 60)
        print("DATA TRANSFORMATION STARTED")
        print("=" * 60)

        # =====================================================
        # Make Copies
        # =====================================================

        X_train = X_train.copy()
        X_test = X_test.copy()

        # =====================================================
        # Print Actual Columns
        # =====================================================

        print("\nActual X_train Columns:")
        print(
            X_train.columns.tolist()
        )

        print("\nActual X_test Columns:")
        print(
            X_test.columns.tolist()
        )

        # =====================================================
        # Create Preprocessor
        # =====================================================

        preprocessor = (
            self.get_preprocessor(
                X_train
            )
        )

        # =====================================================
        # FIT ONLY ON TRAIN DATA
        # =====================================================

        X_train_transformed = (
            preprocessor.fit_transform(
                X_train
            )
        )

        # =====================================================
        # TRANSFORM TEST DATA
        # =====================================================

        X_test_transformed = (
            preprocessor.transform(
                X_test
            )
        )

        # =====================================================
        # Save Preprocessor
        # =====================================================

        joblib.dump(
            preprocessor,
            self.preprocessing_path
        )

        print(
            "\nPreprocessor Saved:",
            self.preprocessing_path
        )

        # =====================================================
        # Shape
        # =====================================================

        print(
            "\nTransformed X_train:",
            X_train_transformed.shape
        )

        print(
            "Transformed X_test:",
            X_test_transformed.shape
        )

        print(
            "\nDATA TRANSFORMATION COMPLETED"
        )

        print("=" * 60)

        return (
            X_train_transformed,
            X_test_transformed
        )