from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI(title="UFC Fight Predictor")

# Open CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load artifacts once at startup ---
print("Loading model and features...")
MODEL = joblib.load("ufc_model.joblib")
FEATURE_COLS = joblib.load("feature_cols.joblib")
FIGHTER_FEATURES = joblib.load("fighter_features.joblib")
print(f"Loaded model with {len(FEATURE_COLS)} features and {len(FIGHTER_FEATURES)} fighters")


# --- Request/response schemas ---
class PredictRequest(BaseModel):
    fighter_a: str
    fighter_b: str


class PredictResponse(BaseModel):
    fighter_a: str
    fighter_b: str
    prob_a_wins: float
    prob_b_wins: float
    favored: str
    top_factors: list[dict]


# --- Prediction logic ---
def build_feature_row(fighter_a: str, fighter_b: str) -> pd.DataFrame:
    """Build the input row the model expects, given two fighter names."""
    if fighter_a not in FIGHTER_FEATURES.index:
        raise HTTPException(404, f"Fighter not found: {fighter_a}")
    if fighter_b not in FIGHTER_FEATURES.index:
        raise HTTPException(404, f"Fighter not found: {fighter_b}")
    if fighter_a == fighter_b:
        raise HTTPException(400, "Pick two different fighters")

    a = FIGHTER_FEATURES.loc[fighter_a]
    b = FIGHTER_FEATURES.loc[fighter_b]

    row = {}

    # Numeric differentials
    skip = {"date", "Stance"}
    stat_cols = [
        c for c in FIGHTER_FEATURES.columns
        if c not in skip and pd.api.types.is_numeric_dtype(FIGHTER_FEATURES[c])
    ]
    for col in stat_cols:
        row[f"diff_{col}"] = a[col] - b[col]

    # Stance one-hots
    for stance in ["Open Stance", "Orthodox", "Sideways", "Southpaw", "Switch"]:
        r_col = f"R_stance_{stance}"
        b_col = f"B_stance_{stance}"
        if r_col in FEATURE_COLS:
            row[r_col] = 1 if a["Stance"] == stance else 0
        if b_col in FEATURE_COLS:
            row[b_col] = 1 if b["Stance"] == stance else 0

    # Default: non-title bout in fighter_a's weight class
    row["title_bout"] = 0
    wc = a.get("weight_class") if "weight_class" in a else None
    for col in FEATURE_COLS:
        if col.startswith("wc_"):
            row[col] = 1 if wc and col == f"wc_{wc}" else 0

    # Fill any missing columns
    for col in FEATURE_COLS:
        row.setdefault(col, 0)

    return pd.DataFrame([[row[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)


def explain_top_factors(fighter_a: str, fighter_b: str, k: int = 5):
    """Return the biggest stat differences between the two fighters, with direction."""
    a = FIGHTER_FEATURES.loc[fighter_a]
    b = FIGHTER_FEATURES.loc[fighter_b]

    interesting = [
        "age", "wins", "losses", "current_win_streak", "longest_win_streak",
        "Reach_cms", "Height_cms", "striking_accuracy", "striking_defense",
        "td_accuracy", "td_defense", "finish_rate", "slpm", "sapm",
        "total_fights", "total_title_bouts",
    ]

    factors = []
    for stat in interesting:
        if stat in a.index and stat in b.index:
            va = float(a[stat]) if pd.notna(a[stat]) else 0.0
            vb = float(b[stat]) if pd.notna(b[stat]) else 0.0
            factors.append({
                "stat": stat,
                "fighter_a": round(va, 3),
                "fighter_b": round(vb, 3),
                "diff": round(va - vb, 3),
            })

    # Sort by absolute size of meaningful differences — normalize by typical range
    factors.sort(key=lambda f: abs(f["diff"]), reverse=True)
    return factors[:k]


# --- Endpoints ---
@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse("index.html")


@app.get("/fighters")
def list_fighters():
    return {"fighters": sorted(FIGHTER_FEATURES.index.tolist())}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    X = build_feature_row(req.fighter_a, req.fighter_b)
    prob_a = float(MODEL.predict_proba(X)[0, 1])
    factors = explain_top_factors(req.fighter_a, req.fighter_b)
    return PredictResponse(
        fighter_a=req.fighter_a,
        fighter_b=req.fighter_b,
        prob_a_wins=round(prob_a, 4),
        prob_b_wins=round(1 - prob_a, 4),
        favored=req.fighter_a if prob_a >= 0.5 else req.fighter_b,
        top_factors=factors,
    )
