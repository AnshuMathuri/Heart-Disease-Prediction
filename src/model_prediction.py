import os
import joblib
import pandas as pd


class ModelPrediction:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.model_path = os.path.join(
            self.artifacts_path,
            "best_model.pkl"
        )

        self.preprocessor_path = os.path.join(
            self.artifacts_path,
            "preprocessor.pkl"
        )

    # =========================================================
    # LOAD MODEL AND PREPROCESSOR
    # =========================================================

    def load_artifacts(self):

        if not os.path.exists(self.model_path):

            raise FileNotFoundError(
                "best_model.pkl not found."
            )

        if not os.path.exists(
            self.preprocessor_path
        ):

            raise FileNotFoundError(
                "preprocessor.pkl not found."
            )

        model = joblib.load(
            self.model_path
        )

        preprocessor = joblib.load(
            self.preprocessor_path
        )

        return model, preprocessor

    # =========================================================
    # FEATURE ENGINEERING
    # =========================================================

    def create_features(self, data):

        data = data.copy()

        # -----------------------------------------------------
        # Age Group
        # -----------------------------------------------------

        age = data["Age"].iloc[0]

        if age < 40:

            data["Age Group"] = "Young"

        elif age <= 59:

            data["Age Group"] = "Middle"

        else:

            data["Age Group"] = "Senior"

        # -----------------------------------------------------
        # BP Category
        # -----------------------------------------------------

        bp = data["RestingBP"].iloc[0]

        if bp < 90:

            data["BP_Category"] = "Low"

        elif bp <= 119:

            data["BP_Category"] = "Normal"

        elif bp <= 129:

            data["BP_Category"] = "Elevated"

        else:

            data["BP_Category"] = "High"

        # -----------------------------------------------------
        # Cholesterol Category
        # -----------------------------------------------------

        cholesterol = data[
            "Cholesterol"
        ].iloc[0]

        if cholesterol < 200:

            data["Cholesterol_Category"] = "Normal"

        elif cholesterol <= 239:

            data["Cholesterol_Category"] = "BorderLine"

        else:

            data["Cholesterol_Category"] = "High"

        # -----------------------------------------------------
        # MaxHR / Age Ratio
        # -----------------------------------------------------

        data["MaxHR_Age_Ratio"] = (
            data["MaxHR"] /
            data["Age"]
        )

        return data

    # =========================================================
    # PREDICT
    # =========================================================

    def predict(self, input_data):

        print("\n" + "=" * 60)
        print("MODEL PREDICTION STARTED")
        print("=" * 60)

        # =====================================================
        # Load Artifacts
        # =====================================================

        model, preprocessor = (
            self.load_artifacts()
        )

        # =====================================================
        # Convert Input to DataFrame
        # =====================================================

        if isinstance(
            input_data,
            dict
        ):

            input_data = pd.DataFrame(
                [input_data]
            )

        elif isinstance(
            input_data,
            pd.DataFrame
        ):

            input_data = input_data.copy()

        else:

            raise TypeError(
                "Input must be dictionary "
                "or pandas DataFrame."
            )

        # =====================================================
        # Invalid Values
        # =====================================================

        if "RestingBP" in input_data.columns:

            input_data["RestingBP"] = (
                input_data["RestingBP"]
                .replace(
                    0,
                    float("nan")
                )
            )

        if "Cholesterol" in input_data.columns:

            input_data["Cholesterol"] = (
                input_data["Cholesterol"]
                .replace(
                    0,
                    float("nan")
                )
            )

        # =====================================================
        # Feature Engineering
        # =====================================================

        input_data = self.create_features(
            input_data
        )

        # =====================================================
        # Transformation
        # =====================================================

        transformed_data = (
            preprocessor.transform(
                input_data
            )
        )

        # =====================================================
        # Prediction
        # =====================================================

        prediction = model.predict(
            transformed_data
        )[0]

        # =====================================================
        # Probability
        # =====================================================

        probability = None

        if hasattr(
            model,
            "predict_proba"
        ):

            probability = (
                model.predict_proba(
                    transformed_data
                )[0][1]
            )

        # =====================================================
        # Result
        # =====================================================

        if prediction == 1:

            result = "Heart Disease"

        else:

            result = "No Heart Disease"

        # =====================================================
        # Print Result
        # =====================================================

        print(
            "\nPrediction:",
            prediction
        )

        print(
            "Result:",
            result
        )

        if probability is not None:

            print(
                "Probability:",
                f"{probability:.4f}"
            )

        print(
            "\nMODEL PREDICTION COMPLETED"
        )

        print("=" * 60)

        return {
            "prediction": int(prediction),
            "result": result,
            "probability": (
                float(probability)
                if probability is not None
                else None
            )
        }