# recommender.py
import os
import pickle
import pandas as pd
import math

DATA_DIR = "data"
MODEL_FILE = os.path.join(DATA_DIR, "yield_model.pkl")

# Default price and cost approximations (INR per ton and INR per kg)
# These are rough defaults. You can replace with region-specific values later.
DEFAULT_CROP_PRICES = {
    "Wheat": 21000,
    "Rice": 22000,
    "Maize": 18000,
    "Sugarcane": 3500,
    "Cotton": 60000,
    "Soybean": 42000,
    "Millet": 20000,
    "Barley": 19000
}
FERTILIZER_COST_PER_KG = 15.0
PESTICIDE_COST_PER_KG = 120.0
LABOUR_COST_PER_HA = 12000.0

def load_assets():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError("Model not trained yet. Run train_model.py first.")
    with open(MODEL_FILE, "rb") as f:
        assets = pickle.load(f)
    return assets

# utility: convert acres -> hectares
def acres_to_hectares(acres):
    try:
        a = float(acres)
    except:
        a = 1.0
    return a * 0.404686

def _safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default

def recommend_for_session(payload, assets, lang="en"):
    """
    payload: dict containing keys: name, crop (optional), state, rainfall, fertilizer, pesticide,
             land_size (acres), season, soil_type, irrigation, labour, risk (low/medium/high)
    assets: dict with "model", "features", "crops"
    """
    model = assets["model"]
    features = assets["features"]
    crop_candidates = assets.get("crops", [])

    # parse user inputs with safe defaults
    annual_rainfall = _safe_float(payload.get("rainfall", payload.get("Annual_Rainfall", 800)), 800)
    fert_per_ha = _safe_float(payload.get("fertilizer", 50), 50)       # kg/ha
    pest_per_ha = _safe_float(payload.get("pesticide", 5), 5)         # kg/ha
    land_acres = _safe_float(payload.get("land_size", payload.get("Area", 1)), 1)
    season_input = str(payload.get("season", payload.get("Season", ""))).strip()
    state_input = str(payload.get("state", payload.get("State", ""))).strip()
    soil_type = str(payload.get("soil_type", payload.get("soil", "unknown"))).strip().lower()
    irrigation = str(payload.get("irrigation", "rainfed")).strip().lower()
    labour = str(payload.get("labour", "medium")).strip().lower()
    risk = str(payload.get("risk", payload.get("risk_appitite", payload.get("risk_appetite","medium")))).strip().lower()

    hectares = acres_to_hectares(land_acres)

    # Ensure season/state/crop one-hot columns exist when constructing row
    def build_row_for_crop(crop_name):
        # numeric base features
        row = {
            "Annual_Rainfall": annual_rainfall,
            "Fertilizer": fert_per_ha,
            "Pesticide": pest_per_ha,
            "Area": hectares  # store area as hectares to match training if that was used
        }
        # fill all categorical columns present in features
        for col in features:
            if col.startswith("Crop_"):
                value = 1 if col.split("Crop_",1)[1].lower() == crop_name.lower() else 0
                row[col] = value
            elif col.startswith("Season_"):
                value = 1 if season_input and col.split("Season_",1)[1].lower() == season_input.lower() else 0
                row[col] = value
            elif col.startswith("State_"):
                value = 1 if state_input and col.split("State_",1)[1].lower() == state_input.lower() else 0
                row[col] = value
            else:
                # numeric columns already set above
                if col not in row:
                    row[col] = row.get(col, 0.0)
        # return row ordered by features
        return [row.get(col, 0.0) for col in features]

    # For each crop candidate predict yield (assume model predicts yield per hectare; adjust as per your dataset)
    results = []
    for crop in crop_candidates:
        X_row = build_row_for_crop(crop)
        df_row = pd.DataFrame([X_row], columns=features)
        try:
            pred_yield_per_ha = float(model.predict(df_row)[0])

            pred_yield_per_ha = max(0.5, min(pred_yield_per_ha, 12))
            if crop.lower() == "coconut":
                pred_yield_per_ha = min(pred_yield_per_ha, 8)
        except Exception as e:
            pred_yield_per_ha = 0.0

        total_yield = pred_yield_per_ha * hectares  # tons (if yield units are tons/ha)
        # Use crop-specific price if available, otherwise average price
        price_per_ton = DEFAULT_CROP_PRICES.get(crop, sum(DEFAULT_CROP_PRICES.values())/max(len(DEFAULT_CROP_PRICES),1))
        # estimate revenue & cost (this is simplistic — replace with better local economics later)
        estimated_revenue = total_yield * price_per_ton * 0.6
        estimated_fert_cost = fert_per_ha * FERTILIZER_COST_PER_KG * hectares
        estimated_pest_cost = pest_per_ha * PESTICIDE_COST_PER_KG * hectares
        estimated_labour_cost = LABOUR_COST_PER_HA * hectares
        estimated_total_cost = estimated_fert_cost + estimated_pest_cost + estimated_labour_cost
        estimated_profit = estimated_revenue - estimated_total_cost

        # Risk-adjust profit estimate depending on irrigation + risk profile
        irrigation_factor = 1.0
        if irrigation in ("none","rainfed","partial"):
            irrigation_factor = 0.9 if irrigation == "partial" else 0.8
        if risk == "low":
            risk_multiplier = 0.95
        elif risk == "high":
            risk_multiplier = 1.05
        else:
            risk_multiplier = 1.0

        risk_adjusted_profit = estimated_profit * irrigation_factor * risk_multiplier

        results.append({
            "crop": crop,
            "pred_yield_per_ha": pred_yield_per_ha,
            "total_yield": total_yield,
            "estimated_revenue": estimated_revenue,
            "estimated_cost": estimated_total_cost,
            "estimated_profit": estimated_profit,
            "risk_adj_profit": risk_adjusted_profit
        })

    # sort by risk-adjusted profit
    results_sorted = sorted(results, key=lambda r: r["risk_adj_profit"], reverse=True)

    # pick top 3 candidates
    top = results_sorted[:3] if results_sorted else []

    # Build human friendly message with tips
    if not top:
        if lang == "hi":
            return "⚠️ मॉडल उपलब्ध नहीं है — कृपया पहले मॉडल को प्रशिक्षित करें।"
        elif lang == "te":
            return "⚠️ మోడల్ అందుబాటులో లేదు — ముందుగా మోడల్‌ను ట్రైన్ చేయండి."
        else:
            return "⚠️ Model not available — please run train_model.py first."

    best = top[0]
    crop_name = best["crop"]
    py = best["pred_yield_per_ha"]
    est_profit = best["risk_adj_profit"]
    est_rev = best["estimated_revenue"]
    est_cost = best["estimated_cost"]

    # tips generation (basic heuristics)
    tips = []
    # soil-based tip
    if "clay" in soil_type:
        tips.append("Clay soils: ensure good drainage and avoid waterlogging; consider raised beds for some crops.")
    elif "sandy" in soil_type:
        tips.append("Sandy soils: apply organic matter to improve water and nutrient retention; split fertilizer doses.")
    elif "loam" in soil_type or "loamy" in soil_type:
        tips.append("Loamy soils: generally good — maintain organic carbon and crop rotation.")
    else:
        tips.append("Maintain soil health by testing pH and applying balanced nutrients as needed.")

    # irrigation tip
    if irrigation in ("drip","sprinkler","irrigated"):
        tips.append("Use efficient irrigation (drip/sprinkler) and schedule based on crop growth stages to save water and improve yield.")
    else:
        tips.append("If rainfed, select drought-tolerant varieties and schedule planting to match rainfall patterns.")

    # fertilizer & pesticide tip
    tips.append("Follow soil test recommendations for fertilizer dosing; avoid blanket high doses — split applications when possible.")
    tips.append("Use integrated pest management (IPM): monitor pests and apply pesticides only when thresholds are exceeded.")

    # labour tip
    if labour in ("low","scarce"):
        tips.append("With limited labour, choose less labour-intensive crops or mechanize operations for sowing/harvesting where possible.")
    else:
        tips.append("Plan labour for peak operations (sowing/harvest) and prioritize training to reduce losses.")

    # market / profit tip
    tips.append("Consider contract farming or local mandi prices before planting to lock in better returns.")
    tips.append("Stagger planting or diversify across 2–3 crops to reduce market/rainfall risk.")

    # construct message in requested language
    if lang == "hi":
        msg = []
        msg.append(f"🌾 सुझावित फसल: {crop_name}")
        msg.append(f"📈 अनुमानित औसत उपज (प्रति हेक्टेयर): {py:.2f}")
        msg.append(f"📦 कुल अनुमानित उपज ({hectares:.2f} ha): {best['total_yield']:.2f} टन")
        msg.append(f"💰 अनुमानित राजस्व: ₹{est_rev:,.0f} | लागत: ₹{est_cost:,.0f} | अनुमानित लाभ (जोखिम समायोजित): ₹{est_profit:,.0f}")
        msg.append("\n🔧 सुझाव:")
        for t in tips:
            msg.append(f"• {t}")
        return "\n".join(msg)
    elif lang == "te":
        msg = []
        msg.append(f"🌾 సూచించిన పంట: {crop_name}")
        msg.append(f"📈 అంచనా చేసిన దిగుబడి (ప్రతి హెక్టరుకు): {py:.2f}")
        msg.append(f"📦 మొత్తం అంచనా దిగుబడి ({hectares:.2f} ha): {best['total_yield']:.2f} టన్నులు")
        msg.append(f"💰 అంచనా ఆదాయం: ₹{est_rev:,.0f} | ఖర్చులు: ₹{est_cost:,.0f} | అంచనా లాభం (రిస్క్ సర్దుబాటు): ₹{est_profit:,.0f}")
        msg.append("\n🔧 సలహాలు:")
        for t in tips:
            msg.append(f"• {t}")
        return "\n".join(msg)
    else:
        # English
        msg = []
        msg.append(f"🌾 Recommended crop: {crop_name}")
        msg.append(f"📈 Estimated yield (per ha): {py:.2f} tons/ha")
        msg.append(f"📦 Estimated total yield ({hectares:.2f} ha): {best['total_yield']:.2f} tons")
        msg.append(f"💰 Est. revenue: ₹{est_rev:,.0f} | est. cost: ₹{est_cost:,.0f} | est. profit (risk-adj): ₹{est_profit:,.0f}")
        msg.append("\n🔧 Practical tips to improve profit:")
        for t in tips:
            msg.append(f"• {t}")
        return "\n".join(msg)
