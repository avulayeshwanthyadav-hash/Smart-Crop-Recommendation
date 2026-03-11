# app.py
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
import sqlite3, json
from recommender import recommend_for_session, load_assets

app = Flask(__name__)
assets = load_assets()
DB = "sessions.db"

def init_db():
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            phone TEXT PRIMARY KEY,
            state INTEGER,
            payload TEXT,
            lang TEXT
        )
    """)
    conn.commit()
    conn.close()
init_db()

# expanded keys to collect the items you requested
KEYS = [
    'name',
    'soil_type',
    'irrigation',
    'land_size',     # acres
    'season',
    'fertilizer',    # kg/ha
    'pesticide',     # kg/ha
    'labour',        # low/medium/high or scarce
    'risk',          # low/medium/high
    'state',
    'crop'           # optional: if user already has a crop in mind; recommender will still rank many crops
]

PROMPTS = {
    "en": {
        "lang": "🌐 Choose language: 1-English, 2-Hindi, 3-Telugu OR type en/hi/te",
        "name": "👋 What is your name?",
        "soil_type": "🌱 Soil type (e.g. loam, sandy, clay):",
        "irrigation": "💧 Irrigation available? (none / rainfed / partial / drip / sprinkler / irrigated):",
        "land_size": "📏 Land size (acres):",
        "season": "🗓️ Season (e.g. Kharif, Rabi, Summer):",
        "fertilizer": "🧪 Fertilizer used (kg/ha):",
        "pesticide": "🧴 Pesticide used (kg/ha):",
        "labour": "👥 Labour availability (low / medium / high):",
        "risk": "⚖️ Risk appetite (low / medium / high):",
        "state": "🗺️ Enter your state:",
        "crop": "🌾 (Optional) If you already plan a crop, type it here, else type 'no' or leave blank:"
    },
    "hi": {
        "lang": "🌐 भाषा चुनें: 1-अंग्रेज़ी, 2-हिंदी, 3-तेलुगू या en/hi/te टाइप करें",
        "name": "👋 आपका नाम क्या है?",
        "soil_type": "🌱 मिट्टी का प्रकार (जैसे: दोमट, रेत, चिकनी):",
        "irrigation": "💧 सिंचाई उपलब्ध? (none / rainfed / partial / drip / sprinkler / irrigated):",
        "land_size": "📏 भूमि का आकार (एकड़ में):",
        "season": "🗓️ मौसम (जैसे: खरीफ, रबी, गर्मी):",
        "fertilizer": "🧪 उपयोग की गई उर्वरक (किग्रा/हेक्टेयर):",
        "pesticide": "🧴 उपयोग की गई कीटनाशक (किग्रा/हेक्टेयर):",
        "labour": "👥 श्रम उपलब्धता (low / medium / high):",
        "risk": "⚖️ जोखिम सहिष्णुता (low / medium / high):",
        "state": "🗺️ अपना राज्य दर्ज करें:",
        "crop": "🌾 (वैकल्पिक) यदि आपने पहले से पका चुना है तो लिखें, अन्यथा 'no' लिखें:"
    },
    "te": {
        "lang": "🌐 భాష ఎంచుకోండి: 1-ఇంగ్లీష్, 2-హింది, 3-తెలుగు లేదా en/hi/te టైప్ చేయండి",
        "name": "👋 మీ పేరు ఏమిటి?",
        "soil_type": "🌱 మట్టివర్గం (ఉదాహరణ: లోం, ఇళ్లిగిన మడి, రేత):",
        "irrigation": "💧 నీటివివరం ఉండాలా? (none / rainfed / partial / drip / sprinkler / irrigated):",
        "land_size": "📏 భూమి పరిమాణం (ఎకరాలు) (note: give in acres):",
        "season": "🗓️ ఋతువు (ఉదా: ఖరీఫ్, రబీ, సమ్మర్):",
        "fertilizer": "🧪 ఎరువుల పరిమాణం (kg/ha):",
        "pesticide": "🧴 పురుగుమందుల పరిమాణం (kg/ha):",
        "labour": "👥 కార్మికులు (low / medium / high):",
        "risk": "⚖️ రిస్క్ రుచి (low / medium / high):",
        "state": "🗺️ మీ రాష్ట్రం నమోదు చేయండి:",
        "crop": "🌾 (ఐచ్ఛికంగా) మీరు ఇప్పటికే పంటను ఎంచుకున్నట్లయితే టైప్ చేయండి, లేకపోతే 'no' రాయండి:"
    }
}

def get_session(phone):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("SELECT state,payload,lang FROM sessions WHERE phone=?", (phone,))
    row = c.fetchone()
    conn.close()
    if row:
        state, payload_json, lang = row
        try:
            payload = json.loads(payload_json)
        except:
            payload = {}
        return state, payload, lang or "en"
    return 0, {}, "en"

def save_session(phone, state, payload, lang):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("INSERT OR REPLACE INTO sessions (phone,state,payload,lang) VALUES (?,?,?,?)",
              (phone, state, json.dumps(payload), lang))
    conn.commit()
    conn.close()

def clear_session(phone):
    conn = sqlite3.connect(DB)
    c = conn.cursor()
    c.execute("DELETE FROM sessions WHERE phone=?", (phone,))
    conn.commit()
    conn.close()

@app.route("/webhook", methods=["POST"])
def webhook():
    phone = request.values.get("From", "")
    text = request.values.get("Body", "").strip()

    resp = MessagingResponse()
    state, payload, lang = get_session(phone)

    # common commands
    if text.lower() == "stop":
        clear_session(phone)
        resp.message("✅ Session stopped. Send any message to start again.")
        return str(resp)
    if text.lower() == "start":
        clear_session(phone)
        resp.message("🌱 Welcome to Smart Crop Advisor!\n" + PROMPTS["en"]["lang"])
        return str(resp)

    if text.lower() == "back":
        state = max(0, state - 1)
        save_session(phone, state, payload, lang)
        if state == 0:
            resp.message(PROMPTS["en"]["lang"])
        else:
            key = KEYS[state-1]
            resp.message(PROMPTS[lang][key])
        return str(resp)

    # initial language selection
    if state == 0:
        map_sel = {"1":"en","2":"hi","3":"te","en":"en","hi":"hi","te":"te"}
        sel = text.lower()
        if sel in map_sel:
            lang = map_sel[sel]
            payload['lang'] = lang
            state = 1
            save_session(phone, state, payload, lang)
            resp.message(PROMPTS[lang][KEYS[0]])
            return str(resp)
        else:
            resp.message(PROMPTS["en"]["lang"])
            return str(resp)

    # collecting fields
    if 1 <= state <= len(KEYS):
        key = KEYS[state-1]
        # store answer
        payload[key] = text
        state += 1
        if state <= len(KEYS):
            save_session(phone, state, payload, lang)
            resp.message(PROMPTS[lang][KEYS[state-1]])
            return str(resp)
        else:
            # all collected: recommend
            save_session(phone, state, payload, lang)
            try:
                message = recommend_for_session(payload, assets, lang)
            except Exception as e:
                message = f"⚠️ Error while recommending: {e}"
            clear_session(phone)
            resp.message(message)
            return str(resp)

    # fallback
    resp.message(PROMPTS["en"]["lang"])
    return str(resp)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
