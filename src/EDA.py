import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


class EDA:
    def __init__(self):
        self.report_path = "artifacts/eda_report.txt"
        self.figures_path = "artifacts/figures"

        os.makedirs(self.figures_path, exist_ok=True)

    def generate_report(self, data):

        with open(self.report_path, "w") as f:

            f.write("========== DATASET SHAPE ==========\n")
            f.write(str(data.shape) + "\n\n")

            f.write("========== DATA TYPES ==========\n")
            f.write(str(data.dtypes) + "\n\n")

            f.write("========== MISSING VALUES ==========\n")
            f.write(str(data.isnull().sum()) + "\n\n")

            f.write("========== DUPLICATES ==========\n")
            f.write(f"Duplicate Rows: {data.duplicated().sum()}\n\n")

            f.write("========== STATISTICAL SUMMARY ==========\n")
            f.write(str(data.describe(include="all")))

        print("EDA Report Saved Successfully")

        # Target Distribution
        plt.figure(figsize=(6,4))
        sns.countplot(x="HeartDisease", data=data)
        plt.title("Heart Disease Distribution")
        plt.savefig(os.path.join(self.figures_path,
                                 "target_distribution.png"))
        plt.close()

        # Correlation Heatmap
        plt.figure(figsize=(10,8))
        sns.heatmap(data.corr(numeric_only=True),
                    annot=True,
                    cmap="coolwarm")
        plt.title("Correlation Heatmap")
        plt.savefig(os.path.join(self.figures_path,
                                 "correlation_heatmap.png"))
        plt.close()

        # Numerical Histograms
        data.hist(figsize=(15,10))
        plt.tight_layout()
        plt.savefig(os.path.join(self.figures_path,
                                 "histograms.png"))
        plt.close()


                # =========================================================
        # Numerical Columns
        # =========================================================

        numerical_columns = data.select_dtypes(
            include="number"
        ).columns

        # Numerical Boxplots
        plt.figure(figsize=(15, 10))

        for i, column in enumerate(numerical_columns, 1):

            plt.subplot(3, 5, i)

            sns.boxplot(y=data[column])

            plt.title(column)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.figures_path,
                "boxplots.png"
            )
        )

        plt.close()


        # =========================================================
        # Categorical Columns
        # =========================================================

        categorical_columns = data.select_dtypes(
            include="object"
        ).columns

        for column in categorical_columns:

            plt.figure(figsize=(7, 5))

            sns.countplot(
                x=column,
                data=data
            )

            plt.title(
                f"{column} Distribution"
            )

            plt.xticks(rotation=20)

            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    self.figures_path,
                    f"{column}_distribution.png"
                )
            )

            plt.close()


        # =========================================================
        # Heart Disease vs Sex
        # =========================================================

        plt.figure(figsize=(7, 5))

        sns.countplot(
            x="Sex",
            hue="HeartDisease",
            data=data
        )

        plt.title(
            "Heart Disease by Sex"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.figures_path,
                "heart_disease_by_sex.png"
            )
        )

        plt.close()


        # =========================================================
        # Heart Disease vs Chest Pain
        # =========================================================

        plt.figure(figsize=(8, 5))

        sns.countplot(
            x="ChestPainType",
            hue="HeartDisease",
            data=data
        )

        plt.title(
            "Heart Disease by Chest Pain Type"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.figures_path,
                "heart_disease_by_chest_pain.png"
            )
        )

        plt.close()


        # =========================================================
        # Heart Disease vs ST Slope
        # =========================================================

        plt.figure(figsize=(7, 5))

        sns.countplot(
            x="ST_Slope",
            hue="HeartDisease",
            data=data
        )

        plt.title(
            "Heart Disease by ST Slope"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.figures_path,
                "heart_disease_by_st_slope.png"
            )
        )

        plt.close()


        # =========================================================
        # Age vs Maximum Heart Rate
        # =========================================================

        plt.figure(figsize=(8, 5))

        sns.scatterplot(
            data=data,
            x="Age",
            y="MaxHR",
            hue="HeartDisease"
        )

        plt.title(
            "Age vs Maximum Heart Rate"
        )

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                self.figures_path,
                "age_vs_maxhr.png"
            )
        )

        plt.close()


        # =========================================================
        # Pairplot
        # =========================================================

        pairplot_columns = [
            "Age",
            "RestingBP",
            "Cholesterol",
            "MaxHR",
            "Oldpeak",
            "HeartDisease"
        ]

        sns.pairplot(
            data[pairplot_columns],
            hue="HeartDisease"
        )

        plt.savefig(
            os.path.join(
                self.figures_path,
                "pairplot.png"
            )
        )

        plt.close()


        # =========================================================
        # Outlier Analysis using IQR
        # =========================================================

        with open(self.report_path, "a") as f:

            f.write(
                "\n\n========== OUTLIER ANALYSIS ==========\n"
            )

            for column in numerical_columns:

                Q1 = data[column].quantile(0.25)

                Q3 = data[column].quantile(0.75)

                IQR = Q3 - Q1

                lower_bound = Q1 - 1.5 * IQR

                upper_bound = Q3 + 1.5 * IQR

                outliers = data[
                    (data[column] < lower_bound) |
                    (data[column] > upper_bound)
                ]

                f.write(
                    f"\n{column}\n"
                )

                f.write(
                    f"Q1: {Q1}\n"
                )

                f.write(
                    f"Q3: {Q3}\n"
                )

                f.write(
                    f"IQR: {IQR}\n"
                )

                f.write(
                    f"Outliers: {len(outliers)}\n"
                )


        # =========================================================
        # Unique Values
        # =========================================================

        with open(self.report_path, "a") as f:

            f.write(
                "\n\n========== UNIQUE VALUES ==========\n"
            )

            for column in data.columns:

                f.write(
                    f"\n{column}\n"
                )

                f.write(
                    f"Unique Count: {data[column].nunique()}\n"
                )

                f.write(
                    f"Values: {data[column].unique()}\n"
                )


        print("Additional EDA Analysis Completed")

        print(
            "EDA Report:",
            self.report_path
        )

        print(
            "EDA Figures:",
            self.figures_path
        )

        print("EDA Figures Saved Successfully")
