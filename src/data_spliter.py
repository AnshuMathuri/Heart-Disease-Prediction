import os
import pandas as pd

from sklearn.model_selection import train_test_split


class TrainTestSplit:

    def __init__(self):

        self.artifacts_path = "artifacts"

        self.train_path = os.path.join(
            self.artifacts_path,
            "train.csv"
        )

        self.test_path = os.path.join(
            self.artifacts_path,
            "test.csv"
        )

        os.makedirs(
            self.artifacts_path,
            exist_ok=True
        )

    def split_data(self,data):

        print("\n"+ "="*60)
        print("Train Test Split")
        print("\n" + "=" *60)

        # Separate X and y
        X=data.drop("HeartDisease",axis=1)

        y=data["HeartDisease"]

        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

        # Create Train data
        train_data=X_train.copy()
        train_data["HeratDisease"]=y_train

        # Create Test data
        test_data=X_test.copy()
        test_data["HeartDisease"]=y_test

    # save the train data
        train_data.to_csv(self.train_path,index=False)

    # save the test data
        test_data.to_csv(self.test_path,index=False)    


        # Information
        print("\nOriginal Data Shape:")
        print(data.shape)

        print("\nTraining Data Shape:")
        print(train_data.shape)

        print("\nTesting Data Shape:")
        print(test_data.shape)

        print("\nTrain Data Saved:")
        print(self.train_path)

        print("\nTest Data Saved:")
        print(self.test_path)

        print("\nTRAIN TEST SPLIT COMPLETED")
        print("=" * 60)

        return (
            X_train,
            X_test,
            y_train,
            y_test
        )