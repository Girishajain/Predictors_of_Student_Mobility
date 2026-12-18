# Predictors of Student Mobility in High-Diversity Ranked Higher Education Institutions of India

Code to reproduce the analyses reported in the manuscript.

## Data

`data/student_mobility_analysis.xlsx`, sheet `Official_Institution` — 845 undergraduates
enrolled in NIRF-listed high-diversity institutions (537 mobile, 308 non-mobile).

Columns:

| Block | Columns |
|---|---|
| Attitude (13 items) | `ATT_*` |
| Subjective norms (5 items) | `SN_*` |
| Perceived behavioural control (11 items) | `PBC_*` |
| Composite scores | `ATT`, `SN`, `PBC` (row means) |
| Outcome | `Student_Mobility` (1 = mobile, 0 = non-mobile) |
| Demographics | `Gender`, `FamilyType`, `Income`, `Siblings`, `Stream`, `LivedAway`, `Languages`, `SocialMediaInfluence`, `KnowsRankings`, `HasScholarship` |
| Parental (recoded) | `Mother_Edu_Recode`, `Father_Edu_Recode`, `Mother_Emp_Recode`, `Father_Emp_Recode` |

All items use a five-point scale (1 = no influence at all / unimportant,
5 = extreme influence / very important).

## Variable coding

| Variable | Coding |
|---|---|
| Mother / Father education | 0 = Below 10, 10 (SSC), 12; 1 = Diploma, Under Graduate; 2 = Post Graduate, PhD; missing coded 0 |
| Mother employment | 0 = not employed (home maker, unemployed, deceased); 1 = employed |
| Father employment | 0 = not employed; 1 = agriculture, entrepreneur, industrial, service; 2 = education, government, health, IT |
| Languages known | 1, 2, 3, 4 (more than three) |
| Ranking awareness | 0 = no; 1 = knows a few; 2 = knows all |
| Gender | 0 = male; 1 = female |
| Family type | 0 = joint; 1 = nuclear |
| Annual family income | 0 = up to 10 Lakh; 1 = 10-20; 2 = 20-30; 3 = 30+ |
| Lived away / Social media / Scholarship | 0 = no; 1 = yes |

## Scripts

| Script | Produces |
|---|---|
| `src/01_descriptives_and_tests.py` | Sample characteristics; chi-square with Cramer's V (Table 1); Welch t-tests with Cohen's d (Table 2); Spearman correlations between constructs (Table 3) |
| `src/02_logistic_regression.py` | Model 1 and Model 2 fit and coefficients (Table 4, Supplementary S5, S6); per-construct models (Table 5) |
| `src/03_moderation.py` | All 39 construct x moderator interaction models (Table 6, Supplementary S7) |
| `src/04_reliability_and_vif.py` | Cronbach's alpha, CR, AVE (Supplementary S3); VIF within constructs (Supplementary S4) |
| `src/05_figures.py` | Figure 3 correlation matrix; Figure 4 moderation forest plot |

## Reproducing

```bash
pip install -r requirements.txt
python src/01_descriptives_and_tests.py
python src/02_logistic_regression.py
python src/03_moderation.py
python src/04_reliability_and_vif.py
python src/05_figures.py
```

Results are written to `output/` as CSV; figures to `figures/`.

## Note on software

The analyses reported in the manuscript were conducted in OriginPro 2026. The scripts here
reproduce those analyses in Python and are provided for transparency and verification.
Model 1, Model 2 and the construct-level models reproduce the published values exactly.

## Citation

Jain, G., Haroon, A. P., Ganeshan, P., & Rajendran, K. (2026). Predictors of student mobility
in high-diversity ranked higher education institutions of India.

## Licence

MIT
