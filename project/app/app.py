from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import os, math, requests, json
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

# =========================
# ✅ 데이터 로드
# =========================
DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "processed", "merged_daily.csv"))
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"데이터 파일이 없습니다: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df.dropna(subset=["date", "price"], inplace=True)
df["avg_temp"] = pd.to_numeric(df["avg_temp"], errors="coerce")
df["rainfall"] = pd.to_numeric(df["rainfall"], errors="coerce").fillna(0)

UNIT_MAP = {"감자": "20kg", "고구마": "10kg", "배추": "10kg", "무": "20kg", "당근": "20kg"}

# =========================
# ✅ 품목별 RandomForest 모델 학습
# =========================
MODELS = {}
for product, sub in df.groupby("product"):
    sub = sub.dropna(subset=["price", "avg_temp", "rainfall"])
    if len(sub) < 30:
        print(f"[WARN] {product} 데이터 부족으로 모델 생략 ({len(sub)} rows)")
        continue

    try:
        X = sub[["avg_temp", "rainfall"]].values
        y = sub["price"].values

        model = RandomForestRegressor(n_estimators=200, random_state=42)
        model.fit(X, y)
        r2 = round(r2_score(y, model.predict(X)), 3)

        MODELS[product] = {"model": model, "r2": r2}
        print(f"[OK] {product} 모델 학습 완료 (R²={r2})")

    except Exception as e:
        print(f"[ERROR] {product} 모델 학습 실패: {e}")

print(f"[INFO] 총 {len(MODELS)}개 품목 모델 생성됨 -> {list(MODELS.keys())}")

# =========================
# ✅ 메인 페이지
# =========================
@app.route("/")
def index():
    cutoff = df["date"].max() - pd.DateOffset(months=3)
    recent = df[df["date"] >= cutoff].copy()

    recent_json = recent.assign(
        date_str=recent["date"].dt.strftime("%Y-%m-%d"),
        unit=recent["product"].map(UNIT_MAP).fillna("")
    )[["date_str", "product", "price", "avg_temp", "rainfall", "unit"]].to_dict(orient="records")

    return render_template(
        "index.html",
        products=sorted(df["product"].unique()),
        units=UNIT_MAP,
        recent_json=json.dumps(recent_json, ensure_ascii=False)
    )

# =========================
# ✅ 예측 API (비정상기후 보정)
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json() if request.is_json else request.form.to_dict()

        product = data.get("product")
        temp = float(data.get("temp", 20.0))
        rain = float(data.get("rain", 5.0))

        if not product or product not in MODELS:
            return jsonify({"ok": False, "msg": f"{product} 모델이 없습니다."})

        model_info = MODELS[product]
        model, r2 = model_info["model"], model_info["r2"]

        base_pred = float(model.predict([[temp, rain]])[0])

        # ✅ 정상 범위
        NORMAL_TEMP = (10, 25)
        NORMAL_RAIN = (3, 15)

        # ✅ 비정상기후 보정식 (너무 낮거나 높으면 가격 폭등)
        temp_boost = 0
        rain_boost = 0

        if temp < NORMAL_TEMP[0]:
            temp_boost = (NORMAL_TEMP[0] - temp) * 150  # 한파
        elif temp > NORMAL_TEMP[1]:
            temp_boost = (temp - NORMAL_TEMP[1]) * 150  # 폭염

        if rain < NORMAL_RAIN[0]:
            rain_boost = (NORMAL_RAIN[0] - rain) * 100  # 가뭄
        elif rain > NORMAL_RAIN[1]:
            rain_boost = (rain - NORMAL_RAIN[1]) * 100  # 폭우

        adj_pred = base_pred + temp_boost + rain_boost

        # ✅ 안전장치: 음수 방지 + 비정상적 저가 보정
        if adj_pred < 1000:
            adj_pred = 1000 + abs(base_pred) * 0.3 + temp_boost + rain_boost

        return jsonify({
            "ok": True,
            "product": product,
            "pred_price": round(adj_pred),
            "unit": UNIT_MAP.get(product, ""),
            "r2": r2
        })
    except Exception as e:
        return jsonify({"ok": False, "msg": f"예측 오류: {e}"})

# =========================
# ✅ 기상청 초단기 실황 API
# =========================
KMA_KEY = "c99800d527c0551e229e390c3708c487432952b607ff90ab1c0806e456cd3c8f"
KMA_URL = "https://apis.data.go.kr/1360000/VilageFcstInfoService_2.0/getUltraSrtNcst"

def latlon_to_grid(lat, lon):
    RE, GRID, SLAT1, SLAT2, OLON, OLAT, XO, YO = 6371.00877, 5.0, 30.0, 60.0, 126.0, 38.0, 43, 136
    DEGRAD = math.pi / 180.0
    re = RE / GRID
    slat1, slat2, olon, olat = SLAT1*DEGRAD, SLAT2*DEGRAD, OLON*DEGRAD, OLAT*DEGRAD
    sn = math.log(math.cos(slat1)/math.cos(slat2)) / math.log(
        math.tan(math.pi*0.25+slat2*0.5)/math.tan(math.pi*0.25+slat1*0.5)
    )
    sf = (math.tan(math.pi*0.25+slat1*0.5)**sn)*math.cos(slat1)/sn
    ro = re*sf/(math.tan(math.pi*0.25+olat*0.5)**sn)
    ra = re*sf/(math.tan(math.pi*0.25+lat*DEGRAD*0.5)**sn)
    theta = lon*DEGRAD - olon
    theta = max(min(theta, math.pi), -math.pi) * sn
    x, y = ra*math.sin(theta)+XO, ro-ra*math.cos(theta)+YO
    return int(x+0.5), int(y+0.5)

@app.route("/weather")
def weather():
    try:
        lat, lon = float(request.args.get("lat")), float(request.args.get("lon"))
        nx, ny = latlon_to_grid(lat, lon)

        now = datetime.now()
        if now.minute < 40:
            now -= timedelta(hours=1)
        base_time = now.strftime("%H00")
        base_date = now.strftime("%Y%m%d")

        params = {
            "serviceKey": KMA_KEY,
            "numOfRows": 60,
            "dataType": "JSON",
            "base_date": base_date,
            "base_time": base_time,
            "nx": nx,
            "ny": ny
        }

        r = requests.get(KMA_URL, params=params, timeout=6)
        j = r.json().get("response", {}).get("body", {}).get("items", {}).get("item", [])
        if not j:
            return jsonify({"ok": False, "error": "No weather data returned."})

        d = {i["category"]: i["obsrValue"] for i in j if "category" in i}
        sky_map = {"1": "☀️ 맑음", "3": "⛅ 구름많음", "4": "🌧 흐림"}
        out = {
            "temp": round(float(d.get("T1H", 0)), 1),
            "rain": round(float(d.get("RN1", 0) or 0), 1),
            "sky": sky_map.get(str(d.get("SKY", "")), ""),
            "hum": int(float(d.get("REH", 0) or 0))
        }
        return jsonify({"ok": True, "data": out})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})

# =========================
# ✅ 지도 페이지
# =========================
@app.route("/map")
def map_page():
    return render_template("farm_map.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=False)
