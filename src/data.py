from pathlib import Path
import pandas as pd

KEY = ["code_module", "code_presentation", "id_student"]
SPLIT_MAP = {"2013B": "train", "2013J": "train", "2014B": "val", "2014J": "test"}


def load_tables(data_dir: Path) -> dict:
    small = ["assessments", "courses", "studentAssessment",
             "studentInfo", "studentRegistration", "vle"]

    dfs = {}
    for name in small:
        dfs[name] = pd.read_csv(data_dir / f"{name}.csv", na_values="?")

    # fix the inconsistent IMD label
    dfs["studentInfo"]["imd_band"] = dfs["studentInfo"]["imd_band"].replace({"10-20": "10-20%"})

    # big clickstream table: explicit dtypes cut memory from ~1.47 GB to ~149 MB
    vle_dtypes = {
        "code_module": "category",
        "code_presentation": "category",
        "id_student": "int32",
        "id_site": "int32",
        "date": "int16",
        "sum_click": "int16",
    }
    dfs["studentVle"] = pd.read_csv(data_dir / "studentVle.csv",
                                    dtype=vle_dtypes, na_values="?")

    return dfs

def build_cohort(dfs: dict, cutoff: int = 60) -> pd.DataFrame:
    """Students still registered at `cutoff`, with target y and split column."""
    si = dfs["studentInfo"]
    reg = dfs["studentRegistration"]
    c = si.merge(reg, on=KEY, how="left")

    # 1. keep students still registered at the cutoff
    c = c[c["date_unregistration"].isna() | (c["date_unregistration"] >= cutoff)]

    # 2. drop Withdrawn students with no unregistration date (status unknown)
    withdrawn = c["final_result"] == "Withdrawn"
    no_date = c["date_unregistration"].isna()
    c = c[~(withdrawn & no_date)]

    # 3. drop students who registered after the cutoff
    c = c[~(c["date_registration"] > cutoff)]

    c["y"] = (c["final_result"] == "Withdrawn").astype(int)
    c["split"] = c["code_presentation"].map(SPLIT_MAP)
    return c.reset_index(drop=True)