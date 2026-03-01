import os
import pandas as pd

def prf_from_confusion(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1

def main():
    base = os.environ.get("MSMARCO_OUT", os.path.expanduser("~/msmarco_storage/msmarco_data"))

 
    run_dir = os.environ.get("RUN_DIR", os.path.join(base, "results", "run_20260301_152353"))
    cm_path = os.path.join(run_dir, "confusion_counts.csv")

    cm = pd.read_csv(cm_path)

   
    out_rows = []
    for model in cm["model"].unique():
        m = cm[cm["model"] == model]

        tp = int(m[(m["label"] == 1) & (m["prediction"] == 1.0)]["count"].sum())
        fn = int(m[(m["label"] == 1) & (m["prediction"] == 0.0)]["count"].sum())
        fp = int(m[(m["label"] == 0) & (m["prediction"] == 1.0)]["count"].sum())
        tn = int(m[(m["label"] == 0) & (m["prediction"] == 0.0)]["count"].sum())

        prec1, rec1, f11 = prf_from_confusion(tp, fp, fn)
        out_rows.append({
            "model": model,
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision_label1": prec1,
            "recall_label1": rec1,
            "f1_label1": f11
        })

    out = pd.DataFrame(out_rows).sort_values("f1_label1", ascending=False)
    print(out.to_string(index=False))

if __name__ == "__main__":
    main()
