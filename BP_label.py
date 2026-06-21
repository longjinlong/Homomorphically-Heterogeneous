import pandas as pd


class BP_label:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.df = pd.read_csv(self.csv_path)
        self.SBP_column = self.df.iloc[:, 2].dropna()
        self.DBP_column = self.df.iloc[:, 3].dropna()

    def SBP_label(self):
        return self.SBP_column

    def DBP_label(self):
        return self.DBP_column

    def len_SBP_column(self):
        print(len(self.SBP_column))
        return len(self.SBP_column)

    def len_DBP_column(self):
        print(len(self.DBP_column))
        return len(self.DBP_column)
