import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import precision_score, recall_score, f1_score
tr, te = pd.read_csv("train.csv"), pd.read_csv("test.csv")
S = ["S1","S2","S3","S4"]
models = {c: LinearRegression().fit(tr[["SolRad","T_o"]], tr[[s+"_"+c for s in S]].mean(axis=1)) for c in "AV"}
def feats(d):
    """one row per string: difference from the other strings and from expected"""
    out = []
    for s in S:
        f = {}
        for c in "AV":
            allc = d[[x+"_"+c for x in S]]
            f["peer_"+c] = d[s+"_"+c] - allc.median(axis=1)
            f["res_"+c] = d[s+"_"+c] - models[c].predict(d[["SolRad","T_o"]])
        out.append(pd.DataFrame(f))
    return out
Ftr, Fte = pd.concat(feats(tr)), feats(te)
m = IsolationForest(n_estimators=200, random_state=42).fit(Ftr)
thr = np.quantile(m.score_samples(Ftr), 0.01)
scores = np.column_stack([m.score_samples(f) for f in Fte])
pred = scores.min(axis=1) < thr
y = (te["anomaly_class"] != 0).to_numpy()
print("faults", y.sum(), "flagged", pred.sum(), "false alarm rate %.3f" % pred[~y].mean())
print("P %.2f R %.2f F1 %.2f" % (precision_score(y,pred), recall_score(y,pred), f1_score(y,pred)))
print(pd.DataFrame({"c":te.anomaly_class[y].to_numpy(),"hit":pred[y]}).groupby("c").hit.agg(["size","mean"]))
