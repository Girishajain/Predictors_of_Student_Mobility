"""Moderation analysis: 39 construct x moderator interaction models.

Each of the 13 demographic and background variables is tested as a moderator of each of the
three Theory of Planned Behaviour constructs, giving 39 separate binary logistic regression
models. Every model contains three predictors:

    logit(P(mobile)) = b0 + b1*(centred construct) + b2*(moderator) + b3*(construct x moderator)

The reported interaction coefficient is b3. Constructs are mean-centred; moderators are
entered in their recoded form. All models are estimated on the full analytic sample (N = 845).

Reproduces Table 6 and Supplementary Table S7.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from config import load, OUT, OUTCOME, CONSTRUCTS

# ----------------------------------------------------------------- moderators
# Variables already stored in recoded form in the deposited dataset.
MODERATORS = {
    "Gender":                 "Gender",
    "Family type":            "FamilyType",
    "Income":                 "Income",
    "No. of siblings":        "Siblings",
    "Mother education":       "Mother_Edu_Recode",
    "Father education":       "Father_Edu_Recode",
    "Mother employment":      "Mother_Emp_Recode",
    "Father employment":      "Father_Emp_Recode",
    "Lived away":             "LivedAway",
    "Languages known":        "Languages",
    "Social media influence": "SocialMediaInfluence",
    "Ranking awareness":      "KnowsRankings",
    "Has scholarship":        "HasScholarship",
}

DOMAIN = {
    "Gender": "Personal", "Family type": "Personal", "Income": "Personal",
    "No. of siblings": "Personal",
    "Mother education": "Parental", "Father education": "Parental",
    "Mother employment": "Parental", "Father employment": "Parental",
    "Lived away": "Other", "Languages known": "Other",
    "Social media influence": "Other", "Ranking awareness": "Other",
    "Has scholarship": "Other",
}


def moderation(y, construct_centred, moderator):
    """Fit one interaction model and return the interaction term's statistics."""
    moderator_centred = moderator - moderator.mean()
    X = pd.DataFrame({
        "construct":   construct_centred,
        "moderator":   moderator_centred,
        "interaction": construct_centred * moderator_centred,
    })
    model = sm.GLM(y, sm.add_constant(X), family=sm.families.Binomial()).fit()

    b = model.params["interaction"]
    se = model.bse["interaction"]
    return {
        "B": round(b, 3),
        "SE": round(se, 3),
        "wald": round((b / se) ** 2, 2),
        "p": round(model.pvalues["interaction"], 3),
        "OR": round(np.exp(b), 2),
        "CI_low": round(np.exp(b - 1.96 * se), 2),
        "CI_high": round(np.exp(b + 1.96 * se), 2),
        "n": int(len(y)),
    }


def stars(p):
    if p < .001:
        return "***"
    if p < .01:
        return "**"
    if p < .05:
        return "*"
    if p < .10:
        return "†"
    return ""


def main():
    df = load()
    y = df[OUTCOME]

    rows = []
    for name, column in MODERATORS.items():
        moderator = pd.to_numeric(df[column], errors="coerce")
        if moderator.isna().any():
            raise ValueError(f"{column} contains missing values; check the recoding")

        for key, (label, _) in CONSTRUCTS.items():
            result = moderation(y, df["C_" + key], moderator)
            rows.append({"domain": DOMAIN[name], "moderator": name, "construct": label,
                         **result, "sig": stars(result["p"])})

    results = pd.DataFrame(rows)
    results.to_csv(OUT / "table6_moderation_full.csv", index=False)

    # Compact grid matching Table 6 in the manuscript: B with significance markers
    grid = results.assign(cell=results.B.map("{:+.3f}".format) + results.sig)
    grid = grid.pivot(index="moderator", columns="construct", values="cell")
    grid = grid.reindex(list(MODERATORS))[[label for _, (label, _) in CONSTRUCTS.items()]]
    grid.to_csv(OUT / "table6_moderation_grid.csv")

    print(f"{len(results)} interaction models estimated (N = {len(y)})\n")
    print("Significant and marginal interactions:")
    flagged = results[results.p < .10].sort_values("p")
    print(flagged[["moderator", "construct", "B", "SE", "wald", "p", "OR"]]
          .to_string(index=False))

    n_sig = (results.p < .05).sum()
    print(f"\n{n_sig} of {len(results)} interactions significant at p < .05")

    # Multiple-comparison context
    bonferroni = .05 / len(results)
    print(f"Bonferroni-corrected threshold: p < {bonferroni:.5f} "
          f"({(results.p < bonferroni).sum()} surviving)")

    print("\nTable 6 grid:")
    print(grid.to_string())


if __name__ == "__main__":
    main()
