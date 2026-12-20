"""Mô hình predict đơn giản: dự báo lợi suất tháng từ đặc trưng biết tại đầu tháng (khung tham chiếu Gu, Kelly & Xiu, 2020).

Dòng (tháng t, mã) của bảng đặc trưng theo thời điểm chỉ chứa thông tin tới cuối t−1 (BCTC theo độ trễ tháng 5);
mục tiêu là lợi suất đơn tháng t. Chuẩn hoá chéo theo tháng, winsorize 1–99%.
Chia theo thời gian: huấn luyện tháng mục tiêu ≤ mốc cắt; kiểm tra từ mốc cắt + 1 + khoảng cách.
So với phương án ngây thơ (trung bình lịch sử của tập huấn luyện)."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

DAC_TRUNG = ["dong_luong_12_1", "ls_thang_truoc", "bien_dong_12", "beta_36", "roa", "d_roa", "fscore_9", "thanh_khoan_log"]


def tao_mau(dai: pd.DataFrame, ls: pd.DataFrame, cac_ma: set | None = None) -> pd.DataFrame:
    """Bảng mẫu (thang, ma, đặc trưng, ls_muc_tieu) từ bảng đặc trưng theo thời điểm; chỉ giữ mã trong `cac_ma` (nếu có)
    và dòng có mục tiêu. bien_dong_12 = σ 12 tháng tới t−1; ls_thang_truoc = lợi suất tháng t−1."""
    bd12 = ls.rolling(12, min_periods=9).std().shift(1)
    them = pd.DataFrame({"bien_dong_12": bd12.stack(future_stack=True), "ls_muc_tieu": ls.stack(future_stack=True)})
    them.index.names = ["thang", "ma"]
    d = dai[["thang", "ma", "dong_luong_12_1", "ls_thang", "beta_36", "roa", "d_roa", "fscore_9", "gtgd_60"]].copy()
    if cac_ma is not None:
        d = d[d["ma"].isin(cac_ma)]
    d = d.rename(columns={"ls_thang": "ls_thang_truoc"})
    d["thanh_khoan_log"] = np.log(d["gtgd_60"].where(d["gtgd_60"] > 0))
    d = d.merge(them.reset_index(), on=["thang", "ma"], how="left")
    return d.dropna(subset=["ls_muc_tieu"]).drop(columns=["gtgd_60"]).reset_index(drop=True)


def chuan_hoa_cheo(d: pd.DataFrame, cot: list[str], winsor: tuple[float, float]) -> pd.DataFrame:
    """Winsorize 1–99% và chuẩn hoá z theo từng tháng; giá trị thiếu = 0 (bằng trung bình chéo) sau chuẩn hoá."""
    d = d.copy()
    g = d.groupby("thang")
    for c in cot:
        lo, hi = g[c].transform(lambda s: s.quantile(winsor[0])), g[c].transform(lambda s: s.quantile(winsor[1]))
        x = d[c].clip(lo, hi)
        tb, sd = x.groupby(d["thang"]).transform("mean"), x.groupby(d["thang"]).transform("std")
        d[c] = ((x - tb) / sd.where(sd > 0)).fillna(0.0).astype("float32")
    return d


def chia_theo_thoi_gian(d: pd.DataFrame, moc_cat: pd.Period, khoang_cach: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train: tháng mục tiêu ≤ mốc cắt; Test: tháng mục tiêu ≥ mốc cắt + 1 + khoảng cách."""
    return d[d["thang"] <= moc_cat], d[d["thang"] >= moc_cat + 1 + khoang_cach]


def lay_mau_train(tr: pd.DataFrame, toi_da: int, seed: int) -> pd.DataFrame:
    """Quá `toi_da` quan sát thì lấy mẫu ngẫu nhiên cố định seed (ghi rõ trong tài liệu)."""
    return tr.sample(toi_da, random_state=seed).sort_values(["thang", "ma"]) if len(tr) > toi_da else tr


def _danh_gia(y: np.ndarray, du: np.ndarray, ngay_tho: float) -> dict:
    """RMSE, MAE và R² ngoài mẫu so với phương án ngây thơ."""
    sse, sse0 = float(((y - du) ** 2).sum()), float(((y - ngay_tho) ** 2).sum())
    return {"rmse": float(np.sqrt(np.mean((y - du) ** 2))), "mae": float(np.mean(np.abs(y - du))), "r2_so_voi_ngay_tho": 1 - sse / sse0}


def ic_va_top_bottom(te: pd.DataFrame, cot_du: str, ty_le: float = 0.1) -> dict:
    """IC (Spearman dự báo–thực tế) theo tháng và chênh lệch lợi suất nhóm top–bottom 10%."""
    ics, tb = [], []
    for _, g in te.groupby("thang"):
        if len(g) < 20:
            continue
        ics.append(stats.spearmanr(g[cot_du].to_numpy(float), g["ls_muc_tieu"].to_numpy(float))[0])
        k = max(1, int(len(g) * ty_le))
        s = g.sort_values(cot_du)
        tb.append(s["ls_muc_tieu"].tail(k).mean() - s["ls_muc_tieu"].head(k).mean())
    ics, tb = np.array(ics), np.array(tb)
    t_ic = ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))) if len(ics) > 2 else np.nan
    t_tb = tb.mean() / (tb.std(ddof=1) / np.sqrt(len(tb))) if len(tb) > 2 else np.nan
    return {"ic_tb": float(ics.mean()) if len(ics) else np.nan, "t_ic": float(t_ic), "so_thang_ic": int(len(ics)),
            "top_bottom_tb_thang": float(tb.mean()) if len(tb) else np.nan, "t_top_bottom": float(t_tb)}


def huan_luyen_danh_gia(tr: pd.DataFrame, te: pd.DataFrame, p: dict) -> tuple[dict, pd.DataFrame]:
    """Huấn luyện RF + hồi quy tuyến tính trên mục tiêu đã winsorize; đánh giá train/test so với ngây thơ; IC; top–bottom."""
    Xtr, ytr = tr[DAC_TRUNG].values, tr["ls_muc_tieu"].values.astype(float)
    lo, hi = np.quantile(ytr, p["winsor"])
    ytr_w = np.clip(ytr, lo, hi)
    Xte, yte = te[DAC_TRUNG].values, te["ls_muc_tieu"].values.astype(float)
    ngay_tho = float(ytr.mean())
    rf = RandomForestRegressor(n_estimators=p["so_cay"], max_depth=p["do_sau_chinh"], min_samples_leaf=p["la_toi_thieu"],
                               random_state=p["random_state"], n_jobs=1).fit(Xtr, ytr_w)
    lr = LinearRegression().fit(Xtr, ytr_w)
    kq = {"ngay_tho_trung_binh_lich_su": ngay_tho, "so_qs_train": int(len(tr)), "so_qs_test": int(len(te)),
          "thang_train": [str(tr["thang"].min()), str(tr["thang"].max())],
          "thang_test": [str(te["thang"].min()), str(te["thang"].max())], "mo_hinh": {}}
    te = te.copy()
    for ten, m in [("random_forest", rf), ("hoi_quy_tuyen_tinh", lr)]:
        te[f"du_{ten}"] = m.predict(Xte)
        kq["mo_hinh"][ten] = {"train": _danh_gia(ytr, m.predict(Xtr), ngay_tho), "test": _danh_gia(yte, te[f"du_{ten}"].values, ngay_tho),
                              **ic_va_top_bottom(te, f"du_{ten}")}
    kq["mo_hinh"]["ngay_tho"] = {"train": _danh_gia(ytr, np.full(len(ytr), ngay_tho), ngay_tho),
                                 "test": _danh_gia(yte, np.full(len(yte), ngay_tho), ngay_tho)}
    kq["tam_quan_trong_rf"] = dict(zip(DAC_TRUNG, map(float, rf.feature_importances_)))
    kq["he_so_tuyen_tinh"] = dict(zip(DAC_TRUNG, map(float, lr.coef_)))
    return kq, te


def duong_cong_do_sau(tr: pd.DataFrame, te: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Sai số train/test theo độ sâu cây (các mức cố định trước, chạy một lần): nhận biết overfit/underfit."""
    Xtr, ytr = tr[DAC_TRUNG].values, tr["ls_muc_tieu"].values.astype(float)
    lo, hi = np.quantile(ytr, p["winsor"])
    Xte, yte = te[DAC_TRUNG].values, te["ls_muc_tieu"].values.astype(float)
    rows = []
    for d in p["cac_do_sau"]:
        m = RandomForestRegressor(n_estimators=p["so_cay"] // 2, max_depth=d, min_samples_leaf=max(1, p["la_toi_thieu"] // 5),
                                  random_state=p["random_state"], n_jobs=1).fit(Xtr, np.clip(ytr, lo, hi))
        rows.append({"do_sau": d, "rmse_train": float(np.sqrt(np.mean((ytr - m.predict(Xtr)) ** 2))),
                     "rmse_test": float(np.sqrt(np.mean((yte - m.predict(Xte)) ** 2)))})
    return pd.DataFrame(rows)
