from src.data_ingestion import DataIngestion
from src.EDA import EDA
from src.data_spliter import TrainTestSplit
from src.data_cleaning import DataCleaning
from src.feature_engineering import FeatureEngineering
from src.feature_selection import FeatureSelection
from src.data_transformation import DataTransformation
from src.model_training import ModelTraining
from src.cross_validation import CrossValidation
from src.model_evaluation import ModelEvaluation
from src.model_selection import ModelSelection


def main():

    # =========================================================
    # 1. DATA INGESTION
    # =========================================================

    print("\n" + "=" * 70)
    print("1. DATA INGESTION")
    print("=" * 70)

    ingestion = DataIngestion(
        "dataset/Heart_dataset.csv"
    )

    data = ingestion.load_data()

    print(
        "\nDataset Shape:",
        data.shape
    )


    # =========================================================
    # 2. EDA
    # =========================================================

    print("\n" + "=" * 70)
    print("2. EDA")
    print("=" * 70)

    eda = EDA()

    eda.generate_report(
        data
    )

    print("\nEDA Completed")

    # Use your existing EDA methods here
    # Example:
    #
    # eda.basic_information()
    # eda.check_missing_values()
    # eda.check_duplicates()
    # eda.univariate_analysis()
    # eda.bivariate_analysis()
    # eda.correlation_analysis()

    print("\nEDA Completed")


    # =========================================================
    # 3. TRAIN TEST SPLIT
    # =========================================================

    print("\n" + "=" * 70)
    print("3. TRAIN TEST SPLIT")
    print("=" * 70)

    splitter = TrainTestSplit()

    X_train, X_test, y_train, y_test = (
        splitter.split_data(data)
    )

    print(
        "\nX_train:",
        X_train.shape
    )

    print(
        "X_test:",
        X_test.shape
    )

    print(
        "y_train:",
        y_train.shape
    )

    print(
        "y_test:",
        y_test.shape
    )


    # =========================================================
    # 4. DATA CLEANING
    # =========================================================

    print("\n" + "=" * 70)
    print("4. DATA CLEANING")
    print("=" * 70)

    cleaning = DataCleaning()

    X_train, X_test = cleaning.clean_data(
        X_train,
        X_test
    )

    print(
        "\nCleaned X_train:",
        X_train.shape
    )

    print(
        "Cleaned X_test:",
        X_test.shape
    )


    # =========================================================
    # 5. FEATURE ENGINEERING
    # =========================================================

    print("\n" + "=" * 70)
    print("5. FEATURE ENGINEERING")
    print("=" * 70)

    feature_engineering = FeatureEngineering()

    X_train = feature_engineering.feature(
        X_train,
        data_type="train"
    )

    X_test = feature_engineering.feature(
        X_test,
        data_type="test"
    )

    print(
        "\nFeature Engineered X_train:",
        X_train.shape
    )

    print(
        "Feature Engineered X_test:",
        X_test.shape
    )


    # =========================================================
    # 6. FEATURE SELECTION
    # =========================================================

    print("\n" + "=" * 70)
    print("6. FEATURE SELECTION")
    print("=" * 70)

    feature_selection = FeatureSelection()

    (
        X_train,
        selected_features
    ) = feature_selection.select_features(
        X_train,
        y_train
    )

    # Apply SAME selected features to test
    X_test = X_test[
        selected_features
    ]

    print(
        "\nSelected Features:"
    )

    for feature in selected_features:
        print(
            "-",
            feature
        )

    print(
        "\nSelected X_train:",
        X_train.shape
    )

    print(
        "Selected X_test:",
        X_test.shape
    )


    # =========================================================
    # 7. DATA TRANSFORMATION
    # =========================================================

    print("\n" + "=" * 70)
    print("7. DATA TRANSFORMATION")
    print("=" * 70)

    transformation = DataTransformation()

    (
        X_train_transformed,
        X_test_transformed
    ) = transformation.initiate_data_transform(
        X_train,
        X_test
    )

    print(
        "\nTransformed X_train:",
        X_train_transformed.shape
    )

    print(
        "Transformed X_test:",
        X_test_transformed.shape
    )


    # =========================================================
    # 8. MODEL TRAINING
    # =========================================================

    print("\n" + "=" * 70)
    print("8. MODEL TRAINING")
    print("=" * 70)

    model_training = ModelTraining()

    trained_models = model_training.train_models(
        X_train_transformed,
        y_train
    )

    print(
        "\nModels Trained:"
    )

    for name in trained_models.keys():
        print(
            "-",
            name
        )


    # =========================================================
    # 9. CROSS VALIDATION
    # =========================================================

    print("\n" + "=" * 70)
    print("9. CROSS VALIDATION")
    print("=" * 70)

    cross_validation = CrossValidation()

    cv_results = cross_validation.validate_models(
        trained_models,
        X_train_transformed,
        y_train
    )

    print(
        "\nCross Validation Results:"
    )

    print(
        cv_results
    )


    # =========================================================
    # 10. MODEL EVALUATION
    # =========================================================

    print("\n" + "=" * 70)
    print("10. MODEL EVALUATION")
    print("=" * 70)

    evaluation = ModelEvaluation()

    evaluation_results = evaluation.evaluate_models(
        trained_models,
        X_test_transformed,
        y_test
    )

    print(
        "\nEvaluation Results:"
    )

    print(
        evaluation_results
    )


    # =========================================================
    # 11. MODEL SELECTION
    # =========================================================

    print("\n" + "=" * 70)
    print("11. MODEL SELECTION")
    print("=" * 70)

    model_selection = ModelSelection()

    (
        best_model_name,
        best_model
    ) = model_selection.select_best_model(
        trained_models,
        evaluation_results
    )

    print(
        "\nBest Model:",
        best_model_name
    )


    # =========================================================
    # PIPELINE COMPLETED
    # =========================================================

    print("\n" + "=" * 70)
    print("END-TO-END ML PIPELINE COMPLETED")
    print("=" * 70)

    print(
        "\nBest Model:",
        best_model_name
    )

    print(
        "\nArtifacts generated inside:"
    )

    print(
        "artifacts/"
    )


# =============================================================
# ENTRY POINT
# =============================================================

if __name__ == "__main__":

    main()