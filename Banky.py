import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class Banky:
    '''
        Banky is responsible for preparing the csv banknote data for model consumption.
    '''
    def __init__(self, test_size: float = 0.2, random_state: int = 67):
        dataset_path = Path(__file__).parent / "datasets" / "banknote_data.csv"
        self.df = pd.read_csv(dataset_path)

        self._prepare_data(test_size, random_state)

    def get_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.X_train, self.y_train)

    def get_testing_data(self) -> tuple[np.ndarray, np.ndarray]:
        return (self.X_test, self.y_test)

    def _prepare_data(self, test_size: float = 0.2, random_state: int = 67) -> None:
        self.X = self.df[["variance", "skewness", "curtosis", "entropy"]].to_numpy(dtype=float)
        self.y = self.df["class"].to_numpy(dtype=int)

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y,
            test_size=test_size,
            random_state=random_state,
            stratify=self.y,
        )

        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

    @staticmethod
    def inspect_df(dataframe) -> None:
        rows, columns = dataframe.shape
        print(f"Banknotes — {rows:,} rows, {columns} columns\n")

        print(dataframe.head(8).to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        ))

        print("\nClass counts")
        print(dataframe["class"].value_counts().sort_index().to_string())