import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import requests, re, numpy as np, socket
from pathlib import Path
import streamlit.components.v1 as components

# ================================
# 🔹 경로 및 서버주소
# ================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "merged_daily.csv"
HOST_IP = socket.gethostbyname(socket.gethostname())
FLASK_URL = f"http://{HOST_IP}:5001"

# ================================
# 🔹 숫자 변환 함수 (이걸 먼저 정의해야 함)
# ================================
def to_num(s):
    if pd.isna(s):
        return np.nan
    s = re.sub(r"[^\d\.\-]", "", str(s))
    if s in ("", "-"):
        return np.nan
    try:
        return float(s)
    except:
        return np.nan

# ================================
# 🔹 데이터 로드 함수
# ================================
@st.cache_data
def load_df():
    df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
    df.columns = [c.lower().strip() for c in df.columns]
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ["price", "avg_temp", "rainfall"]:
        if c in df.columns:
            df[c] = df[c].map(to_num)
    if "product" in df.columns:
        df["product"] = df["product"].astype(str).str.strip()
    need = [c for c in ["date", "price", "avg_temp", "rainfall", "product"] if c in df.columns]
    df = df.dropna(subset=need)
    return df

# (이 아래부터는 그래프, 예측, 지도 등 기존 코드 동일)


df = load_df()
latest_date = df["date"].max().strftime("%Y-%m-%d")
st.caption(f"📅 데이터 최신일자: {latest_date}")

# -------------------- 필터 --------------------
with st.sidebar:
    st.header("🔎 필터")
    product = st.selectbox("품목", sorted(df["product"].unique()))
    in_temp = st.number_input("평균 기온(℃)", value=20.0, step=0.5)
    in_rain = st.number_input("강수량(mm)", value=5.0, step=0.5)
    date_range = st.date_input("기간", [df["date"].min().date(), df["date"].max().date()])

start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
if start_date > end_date:
    start_date, end_date = end_date, start_date
filtered = df[(df["product"] == product) & (df["date"].between(start_date, end_date))]

# -------------------- 그래프 --------------------
st.subheader(f"📈 {product} 가격 추이")
if filtered.empty:
    st.warning("데이터가 없습니다.")
else:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=filtered["date"],
        y=filtered["price"],
        mode="lines",
        line=dict(color="#2E8B57", width=3),
        name=product
    ))
    fig.update_yaxes(
        tickprefix="원 ",
        tickformat=",",
        separatethousands=True,
        title_text="가격 (원)"
    )
    fig.update_layout(template="simple_white", xaxis_title="날짜", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

# -------------------- 예측 --------------------
st.subheader("🔮 간단 예측 (Flask 모델)")
try:
    payload = {"product": product, "temp": float(in_temp), "rain": float(in_rain)}
    res = requests.post(f"{FLASK_URL}/predict", json=payload, timeout=5)
    if res.status_code != 200:
        st.error(f"서버 오류: {res.status_code} / {res.text}")
    else:
        j = res.json()
        if j.get("ok") and isinstance(j.get("pred_price"), (int, float)):
            st.success(f"📊 예상가격: **{int(j['pred_price']):,}원**  ·  (R²={j.get('r2', 0):.2f})")
        else:
            st.warning(j.get("msg", '예측 실패: 응답 형식이 올바르지 않습니다.'))
except requests.exceptions.ConnectionError:
    st.error("❌ Flask 서버에 연결할 수 없습니다. 먼저 Flask를 실행해주세요 (python app.py).")
except requests.exceptions.Timeout:
    st.warning("⚠️ Flask 서버 응답이 지연 중입니다. 잠시 후 다시 시도해주세요.")
except Exception as e:
    st.error(f"예측 중 오류 발생: {e}")

# -------------------- 지도 --------------------
st.markdown("<hr/>", unsafe_allow_html=True)
st.subheader("🗺️ Kakao 지도 (Flask 연동)")
components.iframe(f"{FLASK_URL}/map", height=650)
