# baseline/baseline_median.py
import pandas as pd
import numpy as np
from smape import smape

def main():
    train = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/train.csv")
    test = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/test.csv")
    sample_out = pd.read_csv("../dataset/68e8d1d70b66d_student_resource/student_resource/dataset/sample_test_out.csv")

    # compute median price from train
    med = train["price"].median()
    print("train count:", len(train), "median price:", med)

    # create predictions (positive floats)
    preds = np.full(len(test), float(med))

    out = pd.DataFrame({"sample_id": test["sample_id"], "price": preds})
    out.to_csv("../outputs/test_out.csv", index=False)
    print("Wrote outputs/test_out.csv with", len(out), "rows")

    # Optional: quick OOF or holdout estimate (if you want to test SMAPE locally):
    # split small holdout from train to estimate expected metric
    train_shuf = train.sample(frac=1.0, random_state=42).reset_index(drop=True)
    hold = train_shuf.sample(n=min(2000, len(train_shuf)//10), random_state=1)
    hold_preds = np.full(len(hold), med)
    print("Approx SMAPE on small holdout:", smape(hold["price"].values, hold_preds))

if __name__ == "__main__":
    main()
