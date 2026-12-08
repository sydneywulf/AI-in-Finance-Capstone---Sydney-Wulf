"""Walk-forward prediction (Section 3.3, Table 3), a pre-specified secondary test.
Target: sales growth t -> t+1, demeaned within year. Features: the controls of the panel
test (including the digital score), ranked to [-1, 1] within year, plus FF12 industry, with
and without the AI score. Expanding window, test years FY2022-24; OLS, elastic net, random
forest, gradient boosting; out-of-sample R2 and a paired bootstrap over firms."""
import pandas as pd

from analysis.common import MODELS, fit_predict, r2_table, rank_transform, winsor_z
from analysis.dml import PC


def run():
    p = pd.read_parquet("data/processed/analysis_panel.parquet")
    p["digital"] = p.digital_tfidf_main; p["AI"] = p.ai_tfidf_main
    p["y"] = winsor_z(p.y_sales, p.fy, z=False); p["y"] = p.y - p.groupby("fy").y.transform("mean")
    s = p.dropna(subset=["y"]).reset_index(drop=True)

    def feats(with_ai):
        F = rank_transform(s, PC + (["AI"] if with_ai else []), s.fy); F = F.loc[:, F.std() > 0]
        return pd.concat([F, pd.get_dummies(s.ff12, prefix="ind", dtype=float)], axis=1)

    preds = []
    for wa in (False, True):
        F = feats(wa)
        for T in (2022, 2023, 2024):
            tr, te = s.fy < T, s.fy == T
            for name in MODELS:
                yhat, _ = fit_predict(name, F[tr], s.loc[tr, "y"], s.loc[tr, "cik"], F[te])
                preds.append(pd.DataFrame({"cik": s.loc[te, "cik"], "fy": T, "model": name, "with_ai": wa,
                                           "y": s.loc[te, "y"], "yhat": yhat, "train_mean": s.loc[tr, "y"].mean()}))
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet("supporting_files/intermediate/walkforward_predictions.parquet")
    T = r2_table(P).rename(columns={"r2_without": "r2_without_ai", "r2_with": "r2_with_ai"})
    T.round(5).to_csv("outputs/tables/walkforward_r2.csv", index=False)
    return T, P


if __name__ == "__main__":
    print(run()[0].round(4).to_string(index=False))
