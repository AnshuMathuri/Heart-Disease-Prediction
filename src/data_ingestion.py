import os
import pandas as pd
import numpy as np
import seaborn as sns


class DataIngestion:

    def __init__(self,file_path):
        self.file_path=file_path

    def load_data(self):

        # Load dataset
        data=pd.read_csv(self.file_path)

        # Create artifacts folder
        os.makedirs("artifacts",exist_ok=True)

        # save raw datasets
        data.to_csv("artifacts/raw.csv",index=False)

        print("\nDatasets loaded secessfully")

        print(f"\nDatsets shape:"
              f"{data.shape[0]} rows * "
              f"{data.shape[1]} columns")

        print(data.head(10))

        return data

    def check_class_balance(self,data):

        print("\n"+"="*60)

        print("Target class Distribution")

        print("="*60)

        class_count=(data["HeartDisease"].value_counts())

        print(class_count)

        print("\nPercentage distribution")
        class_Percentage=(data["HeartDisease"].value_counts(normalize=True)*100)

        print(class_Percentage)

        # class balance check
        if class_Percentage.min()<40:
            print("\n Dataset is Imbalance")

        else:
            print("\n Dataset is balance")
            