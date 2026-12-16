"""
price_updater.py
================
매일 장 마감 후 주가 갱신 → val_score 재계산 → val_report_data.csv 업데이트

구조:
  1. 오늘 종가 수집 (fdr) → price_cache.csv 갱신
  2. 배수 재계산 (PBR·PER·EV/EBITDA·PSR·모멘텀·변동성)
  3. 기존 앙상블 모델로 predict (학습 없음 — 빠름)
  4. val_report_data.csv 갱신 → 대시보드 자동 반영

실행:
  python price_updater.py              # 수동 실행
  python price_updater.py --schedule   # 매일 오후 4시 자동 실행

주의:
  valuation_pipeline.py 를 최소 1회 실행해서 아래 파일이 있어야 한다.
    - price_cache.csv
    - val_final.csv
    - ensemble_model.pkl  (최초 1회 저장됨)
    - label_encoder.pkl
    - feature_cols.pkl
"""

import os
import time
import pickle
import argparse
import warnings
import numpy as np
import pandas as pd
import FinanceDataReader as fdr
from datetime import datetime, date
import schedule

warnings.filterwarnings('ignore')

BASE         = os.path.dirname(os.path.abspath(__file__))
PRICE_CACHE  = os.path.join(BASE, 'price_cache.csv')
VAL_FINAL    = os.path.join(BASE, 'val_final.csv')
REPORT_DATA  = os.path.join(BASE, 'val_report_data.csv')
MODEL_PKL    = os.path.join(BASE, 'ensemble_model.pkl')
LE_PKL       = os.path.join(BASE, 'label_encoder.pkl')
FEAT_PKL     = os.path.join(BASE, 'feature_cols.pkl')
PATH_ANOM    = os.path.join(BASE, 'anomaly_results_final_integrated.csv')
PATH_FIN     = os.path.join(BASE, 'financial_variables_clean.csv')

SLEEP        = 0.15
TARGET_NAMES = {-1: '고평가', 0: '적정', 1: '저평가'}

# 배수 가중치 — Liu et al.(2002)
W_PER = 0.40; W_EV_EBITDA = 0.30; W_PBR = 0.20; W_PSR = 0.10


def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ── STEP 1. 오늘 종가 수집 ────────────────────────────────────────────────────
def update_price_cache():
    log("STEP 1. 오늘 종가 수집 시작")

    df_cache = pd.read_csv(PRICE_CACHE, encoding='utf-8-sig')
    df_cache['stock_code'] = df_cache['stock_code'].astype(str).str.zfill(6)
    tickers = sorted(df_cache['stock_code'].unique().tolist())

    today    = date.today()
    cur_year = today.year
    # 주의: 재무제표는 전년도 기준 — 오늘이 2026년이면 최신 재무는 2025년
    # 주가 갱신은 cur_year로 하되 val_report_data 저장 시 재무연도 기준으로 표기
    fin_year = 2024  # 재무제표 최신 연도 고정 (financial_variables_clean.csv 기준)
    today_str = today.strftime('%Y-%m-%d')

    # 오늘치 이미 있으면 스킵
    if cur_year in df_cache['year'].values:
        existing = df_cache[df_cache['year'] == cur_year]
        if existing['close_yearend'].notna().sum() > len(tickers) * 0.8:
            log(f"  {cur_year}년 데이터 이미 있음 — 갱신만 수행")

    # 발행주식수
    try:
        listing    = fdr.StockListing('KRX')
        listing['Code'] = listing['Code'].astype(str).str.zfill(6)
        shares_map = listing.set_index('Code')['Stocks'].to_dict()
        log(f"  발행주식수 {len(shares_map)}개 수집")
    except Exception as e:
        log(f"  발행주식수 수집 실패: {e}")
        shares_map = {}

    records = []
    done    = 0
    yr      = cur_year
    year_start = f'{yr}-01-01'

    for ticker in tickers:
        row = {'stock_code': ticker, 'year': yr}
        try:
            # 연말 종가 (오늘까지)
            px = fdr.DataReader(ticker, f'{yr}-12-01', today_str)
            if len(px) == 0:
                px = fdr.DataReader(ticker, f'{yr}-11-01', today_str)
            row['close_yearend'] = float(px['Close'].iloc[-1]) if len(px) > 0 else np.nan

            # 월별 종가
            px_full = fdr.DataReader(ticker, year_start, today_str)
            if len(px_full) > 0:
                px_full.index = pd.to_datetime(px_full.index)
                monthly = px_full['Close'].resample('ME').last()
                for m in range(1, 13):
                    mask = monthly.index.month == m
                    row[f'close_m{m:02d}'] = float(monthly[mask].iloc[-1]) if mask.any() else np.nan
            else:
                for m in range(1, 13):
                    row[f'close_m{m:02d}'] = np.nan

            # 시가총액
            shares        = shares_map.get(ticker, np.nan)
            row['shares'] = shares
            row['market_cap'] = row['close_yearend'] * shares \
                if pd.notna(row.get('close_yearend')) and pd.notna(shares) else np.nan

        except Exception:
            row['close_yearend'] = np.nan
            row['market_cap']    = np.nan
            for m in range(1, 13):
                row[f'close_m{m:02d}'] = np.nan

        records.append(row)
        done += 1
        if done % 300 == 0:
            log(f"  진행: {done}/{len(tickers)} ({done/len(tickers)*100:.1f}%)")
        time.sleep(SLEEP)

    df_new = pd.DataFrame(records)

    # 모멘텀·변동성
    close_cols = [f'close_m{m:02d}' for m in range(1, 13)]
    df_new['momentum_12m']    = df_new['close_m12'] / df_new['close_m01'] - 1
    arr = df_new[close_cols].values.astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        ret = np.diff(arr, axis=1) / arr[:, :-1]
    df_new['volatility_annual'] = pd.DataFrame(ret).std(axis=1) * np.sqrt(12)
    df_new.loc[df_new['momentum_12m'].abs() > 10,  'momentum_12m']     = np.nan
    df_new.loc[df_new['volatility_annual'] > 5,    'volatility_annual'] = np.nan
    df_new.loc[df_new['market_cap'] <= 0,           'market_cap']       = np.nan

    # 기존 캐시에서 올해 제거 후 새 데이터로 교체
    df_cache = df_cache[df_cache['year'] != cur_year]
    df_updated = pd.concat([df_cache, df_new], ignore_index=True)
    df_updated.to_csv(PRICE_CACHE, index=False, encoding='utf-8-sig')
    log(f"  price_cache.csv 갱신 완료 ({len(df_updated)}행)")
    return df_new, cur_year


# ── STEP 2. 배수 재계산 ───────────────────────────────────────────────────────
def recalculate_scores(df_price_new, cur_year):
    log("STEP 2. 배수 재계산")
    # 재무제표는 전년도 기준 — 오늘이 2026년이면 최신 재무는 2025년
    fin_year = 2024  # 재무제표 최신 연도 고정

    # 기존 val_final 로드
    df_base = pd.read_csv(VAL_FINAL, encoding='utf-8-sig')
    df_base['stock_code'] = df_base['stock_code'].astype(str).str.zfill(6)

    # 재무원본 로드
    df_fin = pd.read_csv(PATH_FIN, encoding='utf-8-sig')
    df_fin = df_fin[df_fin['fs_div'] == 'CFS'].copy()
    df_fin['stock_code'] = df_fin['stock_code'].astype(str).str.zfill(6)
    df_fin['year']       = df_fin['year'].astype(int)
    df_fin['ebitda_final'] = df_fin['ebitda'].fillna(
        df_fin['operating_income'].fillna(0) + df_fin['depreciation'].fillna(0))

    # anomaly 로드
    df_anom = pd.read_csv(PATH_ANOM, encoding='utf-8-sig')
    df_anom['stock_code'] = df_anom['stock_code'].astype(str).str.zfill(6)
    df_anom['year']       = df_anom['year'].astype(int)

    # 군집 컬럼
    CLUSTER_COL = next(
        (c for c in ['cluster_label','final_cluster_label','final_base_cluster']
         if c in df_anom.columns), 'cluster_label')

    # 올해 재무는 최근 연도 값 사용 (DART는 연 1회 갱신)
    latest_fin_yr = df_fin['year'].max()
    fin_cols = [c for c in ['stock_code','year','total_equity','net_income',
                             'ebitda_final','total_liabilities','revenue','cfo','capex']
                if c in df_fin.columns]

    # 올해 주가 + 최근 재무 결합
    df_price_cur = df_price_new.copy()
    df_price_cur['year'] = fin_year  # 재무제표 기준 연도로 저장

    # 최근 연도 anomaly + 재무
    df_ref = df_anom[df_anom['year'] == df_anom['year'].max()].copy()
    df_ref = df_ref.merge(
        df_fin[df_fin['year'] == latest_fin_yr][fin_cols].drop(columns=['year']),
        on='stock_code', how='left')
    df_ref = df_ref.merge(
        df_price_cur[['stock_code','market_cap','momentum_12m','volatility_annual','close_yearend']],
        on='stock_code', how='left')
    df_ref['year'] = fin_year

    # PBR
    df_ref['pbr'] = np.where(
        df_ref['total_equity'].notna() & (df_ref['total_equity'] > 0) & df_ref['market_cap'].notna(),
        df_ref['market_cap'] / df_ref['total_equity'], np.nan)

    # PER
    df_ref['per'] = np.where(
        df_ref['net_income'].notna() & (df_ref['net_income'] > 0) & df_ref['market_cap'].notna(),
        df_ref['market_cap'] / df_ref['net_income'], np.nan)

    # EV/EBITDA
    if 'ebitda_final' in df_ref.columns and 'total_liabilities' in df_ref.columns:
        df_ref['ev']        = df_ref['market_cap'].fillna(0) + df_ref['total_liabilities'].fillna(0)
        df_ref['ev_ebitda'] = np.where(
            df_ref['ebitda_final'].notna() & (df_ref['ebitda_final'] > 0),
            df_ref['ev'] / df_ref['ebitda_final'], np.nan)
    else:
        df_ref['ev_ebitda'] = np.nan

    # PSR
    if 'revenue' in df_ref.columns:
        df_ref['psr'] = np.where(
            df_ref['revenue'].notna() & (df_ref['revenue'] > 0) & df_ref['market_cap'].notna(),
            df_ref['market_cap'] / df_ref['revenue'], np.nan)
    else:
        df_ref['psr'] = np.nan

    # 군집 내 percentile rank 점수화
    G = [CLUSTER_COL, 'year']
    for col in ['pbr','per','ev_ebitda','psr']:
        if col not in df_ref.columns:
            continue
        # Winsorization
        for keys, idx in df_ref.groupby(G).groups.items():
            upper = df_ref.loc[idx, col].quantile(0.99)
            lower = df_ref.loc[idx, col].quantile(0.01)
            df_ref.loc[idx, col] = df_ref.loc[idx, col].clip(lower=lower, upper=upper)
        # z-score + percentile
        z_out   = pd.Series(np.nan, index=df_ref.index)
        pct_out = pd.Series(np.nan, index=df_ref.index)
        for keys, idx in df_ref.groupby(G).groups.items():
            vals = df_ref.loc[idx, col].dropna()
            if len(vals) < 2: continue
            mu, sigma = vals.mean(), vals.std()
            if sigma > 0:
                z_out.loc[idx] = (df_ref.loc[idx, col] - mu) / sigma
            pct_out.loc[idx] = df_ref.loc[idx, col].rank(pct=True, na_option='keep')
        z_norm = df_ref.groupby('year')[f'{col}'].transform(
            lambda x: ((-z_out) - (-z_out).min()) / ((-z_out).max() - (-z_out).min() + 1e-9))
        df_ref[f'{col}_score'] = (z_norm + (1 - pct_out)) / 2

    # 모멘텀·변동성 점수
    if 'momentum_12m' in df_ref.columns:
        for keys, idx in df_ref.groupby(G).groups.items():
            pct_out = df_ref.loc[idx, 'momentum_12m'].rank(pct=True, na_option='keep')
            df_ref.loc[idx, 'mom_score'] = 1 - pct_out
    if 'volatility_annual' in df_ref.columns:
        for keys, idx in df_ref.groupby(G).groups.items():
            pct_out = df_ref.loc[idx, 'volatility_annual'].rank(pct=True, na_option='keep')
            df_ref.loc[idx, 'vol_score'] = pct_out

    # val_score 합성
    def ws(row, cw):
        tw, ts = 0, 0
        for c, w in cw:
            v = row.get(c, np.nan)
            if pd.notna(v):
                ts += v * w; tw += w
        return ts / tw if tw > 0 else np.nan

    val_cw   = [('per_score',W_PER),('ev_ebitda_score',W_EV_EBITDA),('pbr_score',W_PBR),('psr_score',W_PSR)]
    price_cw = [('mom_score',0.50),('vol_score',0.50)]

    df_ref['val_multiple_score'] = df_ref.apply(lambda r: ws(r, val_cw),   axis=1)
    df_ref['price_risk_score']   = df_ref.apply(lambda r: ws(r, price_cw), axis=1)
    df_ref['val_score']          = df_ref.apply(
        lambda r: ws(r,[('val_multiple_score',0.70),('price_risk_score',0.30)]), axis=1)

    log(f"  val_score 유효: {df_ref['val_score'].notna().sum():,}개")
    return df_ref, CLUSTER_COL


# ── STEP 3. 기존 모델로 예측 ─────────────────────────────────────────────────
def predict_with_model(df_ref, CLUSTER_COL):
    log("STEP 3. 기존 모델로 예측 (학습 없음)")

    if not all(os.path.exists(p) for p in [MODEL_PKL, LE_PKL, FEAT_PKL]):
        log("  모델 파일 없음 — valuation_pipeline.py를 먼저 실행하세요")
        return df_ref

    with open(MODEL_PKL, 'rb') as f: model   = pickle.load(f)
    with open(LE_PKL,    'rb') as f: le      = pickle.load(f)
    with open(FEAT_PKL,  'rb') as f: feat_cols = pickle.load(f)

    # 더미 변수 생성
    df_prep = pd.get_dummies(df_ref, columns=[CLUSTER_COL], prefix='clst')
    # 학습 시 없던 컬럼 채우기
    for c in feat_cols:
        if c not in df_prep.columns:
            df_prep[c] = 0
    avail = [c for c in feat_cols if c in df_prep.columns]

    X = df_prep[avail].fillna(df_prep[avail].median())
    y_pred   = model.predict(X)
    y_proba  = model.predict_proba(X)

    df_ref['lgbm_pred_name'] = [TARGET_NAMES[c] for c in le.inverse_transform(y_pred)]
    cls_list = list(le.classes_)
    df_ref['prob_고평가'] = y_proba[:, cls_list.index(-1)]
    df_ref['prob_적정']   = y_proba[:, cls_list.index(0)]
    df_ref['prob_저평가'] = y_proba[:, cls_list.index(1)]

    log(f"  예측 완료: {len(df_ref):,}개")
    return df_ref


# ── STEP 4. val_report_data.csv 갱신 ─────────────────────────────────────────
def update_report_data(df_ref):
    log("STEP 4. val_report_data.csv 갱신")

    def anomaly_to_risk(g):
        if g in ['Critical','High Risk']:    return '위험'
        if g in ['Medium Risk','Watchlist']: return '주의'
        return '정상'

    MATRIX = {
        ('위험','고평가'):'⚠즉시 회피', ('위험','적정'):'⚠재무위험',  ('위험','저평가'):'⚠Value Trap',
        ('주의','고평가'):'회피 검토',   ('주의','적정'):'관찰 필요',   ('주의','저평가'):'기회 or Trap',
        ('정상','고평가'):'과열 주의',   ('정상','적정'):'관망',        ('정상','저평가'):'★진성 저평가',
    }

    df_ref['risk_grade']   = df_ref['anomaly_grade'].apply(anomaly_to_risk)
    df_ref['final_signal'] = df_ref.apply(
        lambda r: MATRIX.get((r['risk_grade'], str(r.get('val_grade',''))), '기타'), axis=1)

    # 기존 val_report_data 로드 후 올해 추가
    if os.path.exists(REPORT_DATA):
        df_old = pd.read_csv(REPORT_DATA, encoding='utf-8-sig')
        df_old['stock_code'] = df_old['stock_code'].astype(str).str.zfill(6)
        df_old['year']       = df_old['year'].astype(int)
        df_combined = pd.concat([df_old, df_ref], ignore_index=True)
        # 종목별 최신 연도만 유지
        df_combined = df_combined.sort_values('year').groupby('stock_code').last().reset_index()
    else:
        df_combined = df_ref.copy()

    df_combined.to_csv(REPORT_DATA, index=False, encoding='utf-8-sig')
    log(f"  val_report_data.csv 갱신 완료 ({len(df_combined):,}개 종목)")

    # 요약
    for sig in ['★진성 저평가','⚠Value Trap','⚠즉시 회피']:
        n = (df_combined['final_signal']==sig).sum()
        log(f"  {sig}: {n}개")


# ── 메인 실행 ─────────────────────────────────────────────────────────────────
def run_update():
    log("=" * 50)
    log(f"가치평가 일일 업데이트 시작 — {date.today()}")
    log("=" * 50)

    try:
        df_price_new, cur_year = update_price_cache()
        df_ref, CLUSTER_COL   = recalculate_scores(df_price_new, cur_year)
        df_ref                 = predict_with_model(df_ref, CLUSTER_COL)
        update_report_data(df_ref)
        log("=" * 50)
        log("업데이트 완료")
        log("=" * 50)
    except Exception as e:
        log(f"오류 발생: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--schedule', action='store_true', help='매일 오후 4시 자동 실행')
    args = parser.parse_args()

    if args.schedule:
        log("스케줄 모드 시작 — 매일 오후 4:10 자동 실행")
        schedule.every().day.at("16:10").do(run_update)
        run_update()  # 최초 1회 즉시 실행
        while True:
            schedule.run_pending()
            time.sleep(60)
    else:
        run_update()
