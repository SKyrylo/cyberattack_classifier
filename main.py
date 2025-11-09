from model import PNN
from utils import DataPreprocessor, get_accuracy
import pandas as pd
import json
from time import time


def main(config):
    # Initialize train and test datasets
    train = pd.read_csv(config['train_df_path'])
    test = pd.read_csv(config['test_df_path'])

    # Preprocess datasets before utilizing PNN model
    preprocessor = DataPreprocessor()
    train = preprocessor.fit_transform(
        train,
        config['class_1'],
        config['target_class_name']
    )
    test = preprocessor.transform(
        test,
        config['class_1'],
        config['target_class_name']
    )
    y_test = test.pop('target')
    X_test = test.to_numpy()

    train_start = time()
    model = PNN(dataframe=train, sigma=config['sigma']) # Model is trained when initialized
    train_time = time() - train_start

    classification_start = time()
    predictions = model(X_test[:config['test_subset_to_predict']])
    classification_time = time() - classification_start

    accuracy = get_accuracy(predictions, y_test[:config['test_subset_to_predict']])
    print(f"Model training time: {train_time}")
    print(f"Model classification time for {config['test_subset_to_predict']} samples: {classification_time}")
    print(f"Accuracy of PNN ~ {accuracy}")


if __name__ == "__main__":
    with open('config.json', 'r') as file:
        config = json.load(file)
    
    main(config)
