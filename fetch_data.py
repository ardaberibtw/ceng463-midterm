import os
import ssl
import urllib.request
import pandas as pd

ctx = ssl._create_unverified_context()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def download_bytes(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=20) as resp:
        return resp.read()


if __name__ == "__main__":
    # 1. UCI Heart Disease (Cleveland, Hungarian, Switzerland, VA Long Beach)
    urls_heart = {
        "cleveland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
        "hungarian": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.hungarian.data",
        "switzerland": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.switzerland.data",
        "va": "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.va.data",
    }

    cols_heart = [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
    ]

    dfs = []
    for center, url in urls_heart.items():
        lines = download_bytes(url).decode("utf-8", errors="ignore").strip().splitlines()
        rows = [line.split(",") for line in lines if len(line.split(",")) == 14]
        df_c = pd.DataFrame(rows, columns=cols_heart)
        df_c["center"] = center
        dfs.append(df_c)

    df_heart = pd.concat(dfs, ignore_index=True)
    df_heart.to_csv(os.path.join(DATA_DIR, "uci_heart_disease_raw.csv"), index=False)
    print("Saved uci_heart_disease_raw.csv:", df_heart.shape)

    # 2. UCI Auto MPG (for Question 3 regression task)
    mpg_bytes = download_bytes("https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data")
    with open(os.path.join(DATA_DIR, "uci_auto_mpg.data"), "wb") as f:
        f.write(mpg_bytes)
    print("Saved uci_auto_mpg.data:", len(mpg_bytes), "bytes")
