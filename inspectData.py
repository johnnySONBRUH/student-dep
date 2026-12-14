import pandas as pd


def inspect(path):
    print("\n" + path)
    data = pd.read_csv(path, index_col=False)
    for col in data.columns:
        if data[col].dtype != "float64" and data[col].dtype != "int64":
            print(col, set(data[col]))
        else:
            print(col, min(data[col]), max(data[col]))
    print(col)


inspect("Depression Student Dataset.csv")
inspect("student_health_data.csv")
inspect("StressLevelDataset.csv")
