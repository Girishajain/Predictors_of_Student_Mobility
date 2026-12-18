"""Sample characteristics, chi-square tests, Welch t-tests and construct correlations.

Produces Table 1 (demographics), Table 2 (item-level comparisons) and Table 3 (construct
intercorrelations), plus the institution distribution reported in Supplementary Table S1.
"""
import numpy as np
import pandas as pd
from scipy import stats

from config import load, OUT, OUTCOME, ITEMS, LABELS, CONSTRUCTS

df = load()
y = df[OUTCOME]

# ---------------------------------------------------------------- sample
print(f"N = {len(df)}  mobile = {(y == 1).sum()}  non-mobile = {(y == 0).sum()}")

# ------------------------------------------------- Table 1: chi-square tests
DEMOGRAPHICS = ["Gender", "FamilyType", "Income", "Siblings", "Stream",
                "Mother_Education", "Father_Education", "Mother_Employment",
                "Father_Employment", "LivedAway", "Languages",
                "SocialMediaInfluence", "KnowsRankings", "HasScholarship"]

rows = []
for col in DEMOGRAPHICS:
    if col not in df.columns:
        continue
    s = df[col]
    mask = s.notna()
    table = pd.crosstab(s[mask], y[mask])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = int(mask.sum())
    k = min(table.shape[0] - 1, table.shape[1] - 1)
    cramers_v = np.sqrt(chi2 / (n * k))
    rows.append({"variable": col, "n": n, "chi2": round(chi2, 2), "df": dof,
                 "p": round(p, 4), "cramers_v": round(cramers_v, 3)})

chisq = pd.DataFrame(rows)
chisq.to_csv(OUT / "table1_chisquare.csv", index=False)
print("\nChi-square tests (significant):")
print(chisq[chisq.p < .05].to_string(index=False))

# -------------------------------------------- Table 2: Welch t-tests, Cohen's d
rows = []
for col in ITEMS:
    a = df.loc[y == 1, col].dropna()
    b = df.loc[y == 0, col].dropna()
    t, p = stats.ttest_ind(a, b, equal_var=False)
    # Welch-Satterthwaite degrees of freedom
    va, vb, na, nb = a.var(), b.var(), len(a), len(b)
    dof = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    rows.append({"item": LABELS[col], "construct": col.split("_")[0],
                 "M_mobile": round(a.mean(), 2), "M_non_mobile": round(b.mean(), 2),
                 "mean_diff": round(a.mean() - b.mean(), 2),
                 "t": round(t, 2), "df": round(dof, 1), "p": round(p, 4),
                 "cohens_d": round((a.mean() - b.mean()) / pooled, 2)})

ttests = pd.DataFrame(rows)
ttests.to_csv(OUT / "table2_ttests.csv", index=False)
print("\nWelch t-tests (p < .10):")
print(ttests[ttests.p < .10].to_string(index=False))

# ------------------------------------ Table 3: Spearman construct correlations
keys = list(CONSTRUCTS)
corr = pd.DataFrame(index=keys, columns=keys, dtype=float)
for i in keys:
    for j in keys:
        rho, p = stats.spearmanr(df[i], df[j])
        corr.loc[i, j] = round(rho, 3)
corr.to_csv(OUT / "table3_construct_correlations.csv")
print("\nSpearman correlations between constructs:")
print(corr.to_string())

# ------------------------------- Supplementary S1: institution distribution
if "Official_Inst" in df.columns and "Zone" in df.columns:
    inst = (df.groupby(["Zone", "Official_Inst"])
              .agg(n=(OUTCOME, "size"), mobile=(OUTCOME, "sum"))
              .reset_index())
    inst["pct_mobile"] = (100 * inst.mobile / inst.n).round(1)
    inst.sort_values(["Zone", "n"], ascending=[True, False]).to_csv(
        OUT / "suppS1_institutions.csv", index=False)
    print(f"\nInstitutions: {len(inst)}")
