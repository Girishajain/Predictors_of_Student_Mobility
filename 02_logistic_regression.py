"""Binary logistic regression models predicting student mobility.

Model 1  : 29 Theory of Planned Behaviour items
Model 2  : 29 items plus demographic and background variables
Per-construct models: attitude, subjective norms and perceived behavioural control
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import load, OUT, OUTCOME, ITEMS, LABELS, CONSTRUCTS

df = load()
y = df[OUTCOME]


def fit(X, name):
    """Fit a logistic model and return coefficients plus fit statistics."""
    X = X.astype(float)
    model = sm.GLM(y, sm.add_constant(X), family=sm.families.Binomial()).fit()
    null = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial()).fit()

    chi2 = 2 * (model.llf - null.llf)
    n = len(y)
    cox_snell = 1 - np.exp(-chi2 / n)
    nagelkerke = cox_snell / (1 - np.exp(2 * null.llf / n))
    mcfadden = 1 - model.llf / null.llf
    accuracy = ((model.predict() >= 0.5).astype(int) == y).mean()

    coefs = []
    for k in model.params.index:
        if k == "const":
            continue
        b, se = model.params[k], model.bse[k]
        coefs.append({"predictor": LABELS.get(k, k), "B": round(b, 3), "SE": round(se, 3),
                      "wald": round((b / se) ** 2, 2), "p": round(model.pvalues[k], 4),
                      "OR": round(np.exp(b), 2),
                      "CI_low": round(np.exp(b - 1.96 * se), 2),
                      "CI_high": round(np.exp(b + 1.96 * se), 2)})

    stats = {"model": name, "chi2": round(chi2, 2), "df": X.shape[1],
             "nagelkerke_R2": round(nagelkerke, 3), "mcfadden_R2": round(mcfadden, 3),
             "accuracy": round(accuracy, 3), "n": n}
    return pd.DataFrame(coefs), stats


def dummies(series, prefix):
    return pd.get_dummies(series.astype(str), prefix=prefix, drop_first=True)


# ------------------------------------------------------------------ Model 1
X1 = df[ITEMS]
coef1, fit1 = fit(X1, "Model 1")
coef1.to_csv(OUT / "suppS5_model1_coefficients.csv", index=False)

# ------------------------------------------------------------------ Model 2
X2 = pd.concat([
    df[ITEMS],
    pd.to_numeric(df["Gender"], errors="coerce").rename("Gender"),
    pd.to_numeric(df["FamilyType"], errors="coerce").rename("FamilyType"),
    dummies(pd.to_numeric(df["Siblings"], errors="coerce"), "Siblings"),
    dummies(pd.to_numeric(df["Income"], errors="coerce"), "Income"),
    dummies(df["Stream"], "Stream"),
    pd.to_numeric(df["LivedAway"], errors="coerce").rename("LivedAway"),
    dummies(df["Languages"].replace({"More than 3": 4}), "Languages"),
    pd.to_numeric(df["SocialMediaInfluence"], errors="coerce").rename("SocialMedia"),
    dummies(df["KnowsRankings"], "Ranking"),
    pd.to_numeric(df["HasScholarship"], errors="coerce").rename("Scholarship"),
    dummies(pd.to_numeric(df["Mother_Edu_Recode"], errors="coerce"), "MotherEdu"),
    dummies(pd.to_numeric(df["Father_Edu_Recode"], errors="coerce"), "FatherEdu"),
    pd.to_numeric(df["Mother_Emp_Recode"], errors="coerce").rename("MotherEmp"),
    dummies(pd.to_numeric(df["Father_Emp_Recode"], errors="coerce"), "FatherEmp"),
], axis=1)
coef2, fit2 = fit(X2, "Model 2")
coef2.to_csv(OUT / "suppS6_model2_coefficients.csv", index=False)

delta_chi2 = fit2["chi2"] - fit1["chi2"]
delta_df = fit2["df"] - fit1["df"]

pd.DataFrame([fit1, fit2]).to_csv(OUT / "table4_model_fit.csv", index=False)
print(pd.DataFrame([fit1, fit2]).to_string(index=False))
print(f"\nImprovement: delta chi2({delta_df}) = {delta_chi2:.2f}")

# ------------------------------------------------- per-construct models
all_coefs, all_fits = [], []
for key, (label, cols) in CONSTRUCTS.items():
    coefs, stats = fit(df[cols], label)
    coefs.insert(0, "construct", label)
    all_coefs.append(coefs)
    all_fits.append(stats)

pd.concat(all_coefs).to_csv(OUT / "table5_construct_models.csv", index=False)
pd.DataFrame(all_fits).to_csv(OUT / "table5_construct_fit.csv", index=False)
print("\nPer-construct models:")
print(pd.DataFrame(all_fits).to_string(index=False))
