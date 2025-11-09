import pandas as pd
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
import numpy as np


def get_accuracy(pred: list[str], true: list[str]) -> float:
    pred = np.array(pred)
    true = np.array(true)

    return round(np.mean(pred == true), 4)


class DataPreprocessor:
    def __init__(self):
        self.scaler = None
        self.one_hot_encoder = None

        self.categorical_cols = None
        self.numeric_cols = None
        self.encoded_feature_names = None
    
    def fit_transform(
            self,
            dataframe: pd.DataFrame,
            target_classes,
            target_class_name
        ):
        """
        Fit transform the train dataset before transforming test dataset.
        This is done to avoid the test dataset having less one-hot encoded columns than the train dataset.
        """
        # Make a copy to avoid modifying original df
        df = dataframe.copy()

        # Create the target column and drop the original target column
        target_col = df[target_class_name].apply(lambda val: 'positive' if val in target_classes else 'negative')
        df.drop(columns=[target_class_name], inplace=True)
        
        self.categorical_cols = list(df.select_dtypes(include=["object", "category"]).columns)
        self.numeric_cols = list(df.select_dtypes(include=["number"]).columns)

        # One-Hot encode categorical features
        self.one_hot_encoder = OneHotEncoder(sparse_output=False)
        encoded_data = self.one_hot_encoder.fit_transform(df[self.categorical_cols])
        self.encoded_feature_names = self.one_hot_encoder.get_feature_names_out(self.categorical_cols)

        encoded_df = pd.DataFrame(encoded_data, columns=self.encoded_feature_names, index=df.index)

        # Normalize numerical features
        self.scaler = MinMaxScaler()
        scaled_data = self.scaler.fit_transform(df[self.numeric_cols])
        scaled_df = pd.DataFrame(scaled_data, columns=self.numeric_cols, index=df.index)

        # Combine One-Hot encoded and scaled data
        df.drop(columns=self.categorical_cols+self.numeric_cols, inplace=True)
        df = df.join([scaled_df, encoded_df])

        # Insert target column into df
        df['target'] = target_col

        return df

    def transform(
            self,
            dataframe: pd.DataFrame,
            target_classes,
            target_class_name
        ):
        assert self.scaler, "fit_transform the DataPreprocessor before transforming!"
        assert self.one_hot_encoder, "fit_transform the DataPreprocessor before transforming!"

        # Make a copy to avoid modifying original df
        df = dataframe.copy()

        # Create the target column and drop the original target column
        target_col = df[target_class_name].apply(lambda val: 'positive' if val in target_classes else 'negative')
        df.drop(columns=[target_class_name], inplace=True)

        # One-Hot encode categorical features
        encoded_data = self.one_hot_encoder.transform(df[self.categorical_cols])
        encoded_df = pd.DataFrame(encoded_data, columns=self.encoded_feature_names, index=df.index)

        # Normalize numerical features
        scaled_data = self.scaler.transform(df[self.numeric_cols])
        scaled_df = pd.DataFrame(scaled_data, columns=self.numeric_cols, index=df.index)

        # Combine One-Hot encoded and scaled data
        df.drop(columns=self.categorical_cols+self.numeric_cols, inplace=True)
        df = df.join([scaled_df, encoded_df])

        # Insert target column into df
        df['target'] = target_col

        return df
