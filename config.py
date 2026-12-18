"""Shared configuration and data loading."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student_mobility_analysis.xlsx"
SHEET = "data"
OUT = ROOT / "output"
FIGS = ROOT / "figures"
OUT.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)

OUTCOME = "Student_Mobility"

ATT = ["ATT_TypeInstitution", "ATT_AcademicReputation", "ATT_ProgramOffered",
       "ATT_CourseCurriculum", "ATT_CulturalExperience", "ATT_Facilities", "ATT_Safety",
       "ATT_DressCode", "ATT_Infrastructure", "ATT_FacultyProfile", "ATT_Discipline",
       "ATT_CareerOpportunities", "ATT_HigherStudies"]
SN = ["SN_Family", "SN_Friends", "SN_Seniors", "SN_Relatives", "SN_Teachers"]
PBC = ["PBC_Scholarship", "PBC_UnivGuidance", "PBC_Language", "PBC_CostLiving",
       "PBC_SafetyCampus", "PBC_CityLocation", "PBC_CourseFee", "PBC_Ranking",
       "PBC_Reputation", "PBC_CourseAvail", "PBC_NearbyHome"]
ITEMS = ATT + SN + PBC

LABELS = {c: c.split("_", 1)[1] for c in ITEMS}

CONSTRUCTS = {"ATT": ("Attitude", ATT),
              "SN": ("Subjective norms", SN),
              "PBC": ("Perceived behavioural control", PBC)}

EDU_RECODE = {"Below 10": 0, "10 (SSC)": 0, "12": 0,
              "Diploma": 1, "Under Graduate": 1,
              "Post Graduate": 2, "PhD": 2}
NOT_EMPLOYED = ("House maker", "Unemployed", "Deceased")
EMP3 = {"House maker": 0, "Unemployed": 0, "Deceased": 0,
        "Agriculture Sector": 1, "Entreprenur": 1, "Industrial Sector": 1, "Service Provider": 1,
        "Education Sector": 2, "Government Employee": 2, "Health Sector": 2, "IT Sector": 2}


def load():
    """Load the analytic sample and add mean-centred construct scores."""
    df = pd.read_excel(DATA, SHEET)
    df = df[pd.to_numeric(df["ATT"], errors="coerce").notna()].copy()
    for key in CONSTRUCTS:
        df[key] = pd.to_numeric(df[key], errors="coerce")
        df["C_" + key] = df[key] - df[key].mean()
    df[OUTCOME] = pd.to_numeric(df[OUTCOME], errors="coerce")
    return df
