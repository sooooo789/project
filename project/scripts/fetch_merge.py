"""
fetch_merge_local.py
- KAMIS에서 수동으로 다운받은 CSV 파일들(data/raw/kamis/*.csv)을 읽어
  weather_daily.csv와 날짜 기준으로 품목별 병합하여 data/processed/merged_daily.csv 생성
- 인코딩 자동 감지(있으면 chardet 사용), 컬럼 탐지 로직 포함
- 전구간 방어 로직: 안전한 read_csv, 숫자/날짜 정규화, 결측 처리/보간, 상세 로깅
"""

import os
import re
import glob
import pandas as pd
import numpy as np
from datetime import datetime

# optional chardet
try:
    import chardet
    HAVE_CHARDET = True
except Exception:
    HAVE_CHARDET = False

# ---------------- paths
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
KAMIS_DIR = os.path.join(RAW_DIR, "kamis")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(KAMIS_DIR, exist_ok=True)

WEATHER_PATH = os.path.join(RAW_DIR, "weather_daily.csv")
OUTPUT_PATH = os.path.join(PROCESSED_DIR, "merged_daily.csv")

print("Weather path :", WEATHER_PATH)
print("KAMIS dir    :", KAMIS_DIR)
print("Output path  :", OUTPUT_PATH)

# ---------------- utilities
COMMON_ENCODINGS = ("cp949", "utf-8-sig", "utf-8", "euc-kr", "latin1")

def sniff_encoding(path: str) -> str | None:
    """Detect encoding using chardet if available; return None if unsure."""
    if not os.path.exists(path):
        return None
    if HAVE_CHARDET:
        try:
            with open(path, "rb") as f:
                enc = chardet.detect(f.read(10000)).get("encoding")
                return enc
        except Exception:
            return None
    return None

def read_csv_safely(path: str, explicit_enc: str | None = None) -> pd.DataFrame:
    """Robust CSV load with encoding detection and multiple fallbacks."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"file not found: {path}")

    tried = []
    # 1) explicit
    if explicit_enc:
        try:
            df = pd.read_csv(path, encoding=explicit_enc)
            print(f"  [read_csv] using explicit encoding={explicit_enc}")
            return df
        except Exception as e:
            tried.append((explicit_enc, str(e)))

    # 2) sniffed
    sniffed = sniff_encoding(path)
    if sniffed:
        try:
            df = pd.read_csv(path, encoding=sniffed)
            print(f"  [read_csv] using sniffed encoding={sniffed}")
            return df
        except Exception as e:
            tried.append((sniffed, str(e)))

    # 3) common encodings
    for enc in COMMON_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"  [read_csv] using fallback encoding={enc}")
            return df
        except Exception as e:
            tried.append((enc, str(e)))

    # 4) last resort: errors="ignore"
    for enc in COMMON_ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc, engine="python", on_bad_lines="skip")
            print(f"  [read_csv] using engine=python/on_bad_lines=skip encoding={enc}")
            return df
        except Exception as e:
            tried.append((enc + " (python/skip)", str(e)))

    msg = " / ".join([f"{enc}:{err}" for enc, err in tried[:3]])
    raise RuntimeError(f"failed to read CSV: {path} (first errors: {msg})")

def normalize_date_series(s: pd.Series) -> pd.Series:
    """Convert various date-like strings to datetime. Keep NaT if not parseable."""
    # Strip & unify separators like "." "/" "-" mixed
    s = s.astype(str).str.strip()
    # Common fixes: remove trailing weekday/extra text in 괄호 등
    s = s.str.replace(r"\(.*?\)", "", regex=True).str.replace(r"[^\d\-\/\.]", "", regex=True)
    return pd.to_datetime(s, errors="coerce", infer_datetime_format=True)

def to_numeric_series(s: pd.Series) -> pd.Series:
    """Coerce price-like strings to float (remove commas, 원, 공백, 기타 기호)."""
    if not isinstance(s, pd.Series):
        # 방어: 단일 값이 올 경우 Series로 승격
        s = pd.Series(s)
    s = (
        s.astype(str)
         .str.replace(r"[^\d\.\-]", "", regex=True)  # 숫자/점/부호만 남김
         .str.replace(r"^\.$", "", regex=True)       # 단독 '.' 제거
    )
    return pd.to_numeric(s, errors="coerce")

# ---------------- read weather (auto encoding + normalize)
def read_weather(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"weather file not found: {path}")

    w = read_csv_safely(path)

    # normalize column names by heuristic
    rename = {}
    for c in list(w.columns):
        c2 = str(c).strip().lower()
        if any(x in c2 for x in ["날", "일자", "date", "dt", "regday"]):
            rename[c] = "date"
        elif ("평균" in c2) or ("avg" in c2) or ("기온" in c2 and "최" not in c2):
            rename[c] = "avg_temp"
        elif ("강수" in c2) or ("rain" in c2) or ("강우" in c2):
            rename[c] = "rainfall"
        elif ("최저" in c2) or ("min" in c2):
            rename[c] = "min_temp"
        elif ("최고" in c2) or ("max" in c2):
            rename[c] = "max_temp"
    if rename:
        w = w.rename(columns=rename)

    # ensure 'date' present
    if "date" not in w.columns:
        # 마지막 수단: 첫 컬럼을 날짜로 시도
        first = w.columns[0]
        w = w.rename(columns={first: "date"})

    # date parse
    w["date"] = normalize_date_series(w["date"])

    # numeric candidates
    for c in ["avg_temp", "min_temp", "max_temp", "rainfall"]:
        if c in w.columns:
            w[c] = to_numeric_series(w[c])

    # rainfall 없으면 0
    if "rainfall" not in w.columns:
        w["rainfall"] = 0.0

    # clean
    w = w.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # 일부 열만 유지 (불필요 열 제거)
    keep = ["date", "avg_temp", "rainfall", "min_temp", "max_temp"]
    keep = [c for c in keep if c in w.columns]
    w = w[keep]

    print(f"[weather] loaded rows={len(w)} cols={list(w.columns)}")
    return w

weather = read_weather(WEATHER_PATH)

# ---------------- KAMIS helpers (auto detect price & date)
def find_date_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        c2 = str(c).lower()
        if any(x in c2 for x in ["date", "regday", "날", "일자", "기준일"]):
            return c
    # 종종 첫 컬럼이 날짜
    return df.columns[0] if df.shape[1] > 0 else None

def find_price_col(df: pd.DataFrame, date_col: str | None) -> str | None:
    # 1) name-based
    for c in df.columns:
        c2 = str(c).lower()
        if any(x in c2 for x in ["가격", "price", "dpr", "평균가", "avg", "단가"]):
            return c
    # 2) numeric-ish scoring (after stripping commas)
    scores = {}
    for c in df.columns:
        if date_col and c == date_col:
            continue
        # 후보: 숫자 변환 시 결측비율이 낮고 표준편차 큰 열
        ser = to_numeric_series(df[c])
        non_na = ser.notna().mean()
        if non_na > 0.4:  # 절반까지는 아니어도 꽤 숫자로 읽히면 후보
            scores[c] = float(ser.std(skipna=True) or 0.0)
    if scores:
        return max(scores, key=scores.get)
    # 3) 마지막 컬럼
    return df.columns[-1] if df.shape[1] else None

# ---------------- read KAMIS CSVs
kamis_files = sorted(glob.glob(os.path.join(KAMIS_DIR, "*.csv")))
if not kamis_files:
    print("[WARN] no CSV in data/raw/kamis — 넣어놔라 (감자.csv 등). Exiting.")
    raise SystemExit(1)

price_rows: list[dict] = []
for fp in kamis_files:
    fname = os.path.basename(fp)
    product_name = os.path.splitext(fname)[0].strip()
    print(f"[kamis] reading {fname} -> product '{product_name}'")

    try:
        dfk = read_csv_safely(fp)
    except Exception as e:
        print(f"  -> failed to read {fname}: {e}")
        continue

    if dfk.empty:
        print(f"  -> empty CSV: {fname}")
        continue

    date_col = find_date_col(dfk)
    price_col = find_price_col(dfk, date_col)

    if date_col is None or price_col is None:
        print(f"  -> cannot detect date/price columns in {fname}. cols={list(dfk.columns)}")
        continue

    # normalize minimal frame
    dfk = dfk[[date_col, price_col]].copy()
    dfk.columns = ["date", "price_raw"]

    # clean fields
    dfk["date"] = normalize_date_series(dfk["date"])
    dfk["price"] = to_numeric_series(dfk["price_raw"])

    # drop bad rows
    dfk = dfk.dropna(subset=["date", "price"])

    if dfk.empty:
        print(f"  -> no valid rows after cleaning: {fname}")
        continue

    # append
    for _, r in dfk.iterrows():
        price_rows.append(
            {
                "date": r["date"],
                "product": product_name,
                "price": float(r["price"]),
            }
        )

print(f"[kamis] total price rows collected: {len(price_rows)}")

# ---------------- if empty -> abort
price_df = pd.DataFrame(price_rows)
if price_df.empty:
    print("[ERROR] 수집된 KAMIS 데이터가 없습니다. data/raw/kamis/에 CSV를 넣어주세요.")
    raise SystemExit(1)

# ---------------- de-dup by (product, date) via mean
price_df = (
    price_df.groupby(["product", "date"], as_index=False)["price"]
    .mean()
    .sort_values(["product", "date"])
    .reset_index(drop=True)
)

# ---------------- merge weather per product
merged_list: list[pd.DataFrame] = []
for product, grp in price_df.groupby("product", sort=False):
    merged_sub = pd.merge(grp, weather, on="date", how="left")

    # ensure weather columns exist
    for c in ["avg_temp", "rainfall", "min_temp", "max_temp"]:
        if c not in merged_sub.columns:
            merged_sub[c] = np.nan

    # interpolate per product
    for c in ["avg_temp", "rainfall", "min_temp", "max_temp"]:
        merged_sub[c] = (
            merged_sub[c]
            .astype(float)
            .interpolate(method="linear", limit_direction="both")
        )

    merged_list.append(merged_sub)

merged = pd.concat(merged_list, ignore_index=True)
merged = (
    merged.sort_values(["product", "date"])
          .drop_duplicates(subset=["product", "date"])
)

# select & cleanup
keep_cols = [c for c in ["date", "product", "price", "avg_temp", "rainfall", "min_temp", "max_temp"] if c in merged.columns]
merged = merged[keep_cols].dropna(subset=["date", "price"])
merged["product"] = merged["product"].astype(str).str.strip()
merged = merged.sort_values(["product", "date"]).reset_index(drop=True)

# save
merged.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
print("\n[SUCCESS] merged saved:", OUTPUT_PATH)
print(" products:", merged["product"].unique())
print(" rows:", len(merged))
try:
    print(" mean price by product:")
    print(merged.groupby("product")["price"].mean().round(1))
except Exception:
    pass
