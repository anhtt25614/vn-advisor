"""Xây danh mục (Markowitz, 1952; Sharpe, 1966): ước lượng μ, Σ có điều chỉnh sai số, tối ưu có ràng buộc, giải thích kết quả.

Ước lượng (cửa sổ 60 tháng, năm hoá ×12):
  μ: "mau" = trung bình mẫu; "capm" = Rf + β·(bình quân phần bù thị trường); "thu_hep" = λ·mẫu + (1−λ)·CAPM.
  Σ: "mau" = hiệp phương sai mẫu; "ledoit_wolf" = co về mục tiêu có cấu trúc (Ledoit & Wolf, 2004).
Lý do mặc định thu hẹp + Ledoit-Wolf: tối ưu hoá khuếch đại sai số ước lượng (Michaud, 1989).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

PHUONG_AN = ["Chia đều", "Rủi ro thấp nhất", "Sharpe cao nhất"]


def kiem_rang_buoc(n: int, san: float, tran: float) -> str | None:
    """Ràng buộc logic: sàn × N ≤ 1 ≤ trần × N. Trả câu cảnh báo dễ hiểu kèm gợi ý, None nếu ổn."""
    if n == 0:
        return "Chưa có mã nào đạt bộ lọc: hãy nới ngưỡng ở tab Bộ lọc."
    if san * n > 1 + 1e-12:
        return (f"{n} mã × sàn {san:.0%} = {san * n:.0%} > 100%: hãy giảm N xuống tối đa {int(1 / san + 1e-9)} mã "
                f"hoặc hạ sàn xuống ≤ {1 / n:.1%}.")
    if tran * n < 1 - 1e-12:
        return (f"{n} mã × trần {tran:.0%} = {tran * n:.0%} < 100%: cần ít nhất {int(np.ceil(1 / tran - 1e-9))} mã "
                f"hoặc nâng trần lên ≥ {1 / n:.1%}.")
    return None


def chia_deu_trong_tran(ds: list[str], tran: float) -> pd.Series:
    """Chia đều nhưng không mã nào vượt trần; ít mã quá thì tổng < 100% và phần còn lại là tiền."""
    return pd.Series(min(1 / len(ds), tran), index=ds)


def canh_bao_danh_muc(w: pd.Series, gtgd_60: pd.Series, gia: pd.DataFrame, nam_bctc: pd.Series, p: dict, cb: dict,
                      gtgd_toi_thieu: float) -> pd.DataFrame:
    """Cảnh báo từng mã trong danh mục: gần trần, thanh khoản sát ngưỡng, giá giảm sâu sau kỳ BCTC đang dùng.
    gia: giá ngày của các mã trong danh mục (ma, ngay, close). Chỉ cảnh báo, không tự đổi tỷ trọng."""
    rows = []
    for m, ty in w.items():
        if ty >= p["tran"] * cb["ty_le_gan_tran"]:
            rows.append((m, "Tập trung", f"Tỷ trọng {ty:.1%}, gần trần {p['tran']:.0%}"))
        if gtgd_60.get(m, 0) < gtgd_toi_thieu * (1 + cb["bien_thanh_khoan"]):
            rows.append((m, "Thanh khoản", f"GTGD bình quân 60 phiên {gtgd_60.get(m, 0) / 1e9:.2f} tỷ đồng, sát ngưỡng {gtgd_toi_thieu / 1e9:g} tỷ"))
        g = gia[gia["ma"] == m].sort_values("ngay")
        moc = g[g["ngay"] <= pd.Timestamp(int(nam_bctc[m]), 12, 31)]["close"]
        if len(moc) and g["close"].iloc[-1] / moc.iloc[-1] - 1 <= -cb["giam_gia_sau"]:
            rows.append((m, "Giá giảm sâu", f"Giá giảm {1 - g['close'].iloc[-1] / moc.iloc[-1]:.1%} kể từ cuối {int(nam_bctc[m])}; báo cáo tài chính "
                                           f"năm {int(nam_bctc[m])} mà bộ lọc đang dùng chưa phản ánh. Xem tin doanh nghiệp trước khi mua"))
    return pd.DataFrame(rows, columns=["ma", "loai", "noi_dung"])


# ------------------------------------------------------------------ ước lượng
def cua_so_uoc_luong(ls: pd.DataFrame, toi_thieu: int) -> pd.DataFrame:
    """Các tháng mọi mã đều có lợi suất; nếu ít hơn `toi_thieu` tháng thì giữ tháng có ≥ 1 mã và điền ô thiếu bằng
    trung bình cột của mã đó (chỉ để ước lượng)."""
    x = ls.dropna()
    if len(x) >= toi_thieu:
        return x
    x = ls.dropna(how="all")
    return x.fillna(x.mean())


def uoc_luong_mu(x: pd.DataFrame, r_tt: pd.Series, rf_nam: float, che_do: str, lam: float) -> tuple[pd.Series, pd.Series]:
    """μ năm hoá theo chế độ; trả (μ, beta từng mã)."""
    m = r_tt.reindex(x.index).astype(float)
    rf_t = rf_nam / 12
    beta = x.apply(lambda c: np.cov(c.astype(float), m, ddof=1)[0, 1] / np.var(m, ddof=1))
    mau = x.mean() * 12
    capm = rf_nam + beta * (m.mean() - rf_t) * 12
    mu = {"mau": mau, "capm": capm, "thu_hep": lam * mau + (1 - lam) * capm}[che_do]
    return mu, beta


def uoc_luong_sigma(x: pd.DataFrame, che_do: str) -> pd.DataFrame:
    """Σ năm hoá: mẫu hoặc Ledoit-Wolf (sklearn)."""
    if che_do == "ledoit_wolf":
        c = LedoitWolf().fit(x.values.astype(float)).covariance_ * 12
        return pd.DataFrame(c, index=x.columns, columns=x.columns)
    return x.cov() * 12


def sai_so_chuan_mu(x: pd.DataFrame) -> pd.DataFrame:
    """Sai số chuẩn của μ mẫu năm hoá = σ_tháng/√T × 12, so với chính μ: cho thấy μ ước từ vài năm rất nhiễu."""
    mu = x.mean() * 12
    se = x.std(ddof=1) / np.sqrt(len(x)) * 12
    return pd.DataFrame({"mu_mau_nam": mu, "sai_so_chuan_nam": se, "ty_le_se_tren_mu": (se / mu.abs()).replace(np.inf, np.nan)})


# ------------------------------------------------------------------ tối ưu
def hieu_suat(w: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float) -> dict:
    """Lợi suất, độ lệch chuẩn, Sharpe kỳ vọng của danh mục."""
    r = float(w @ mu.values)
    s = float(np.sqrt(w @ cov.values @ w))
    return {"loi_suat": r, "do_lech": s, "sharpe": (r - rf) / s if s > 0 else np.nan}


def rang_buoc_nganh(nganh: pd.Series | None, tran_nganh: float | None) -> list:
    """Ràng buộc trần tỷ trọng theo ngành (tuỳ chọn): tổng tỷ trọng mỗi ngành ≤ trần."""
    if nganh is None or tran_nganh is None:
        return []
    return [{"type": "ineq", "fun": lambda w, c=(nganh == n).to_numpy(dtype=float): tran_nganh - w @ c}
            for n in nganh.dropna().unique()]


def toi_uu(muc_tieu, n: int, san: float, tran: float, so_diem: int, seed: int, rb_them: list | None = None) -> tuple[np.ndarray, dict]:
    """SLSQP nhiều điểm xuất phát (chia đều + Dirichlet cố định seed); tổng = 1, sàn ≤ w ≤ trần. Trả (w, thông tin hội tụ)."""
    rb = [{"type": "eq", "fun": lambda w: w.sum() - 1}] + (rb_them or [])
    rng = np.random.default_rng(seed)
    diem = [np.full(n, 1 / n)] + [rng.dirichlet(np.ones(n)) for _ in range(max(0, so_diem - 1))]
    tot, so_hoi_tu = None, 0
    for w0 in diem:
        w0 = np.clip(w0, san, tran)
        kq = minimize(muc_tieu, w0 / w0.sum(), method="SLSQP", bounds=[(san, tran)] * n, constraints=rb,
                      options={"maxiter": 1000, "ftol": 1e-12})
        hop_le = (kq.success and abs(kq.x.sum() - 1) < 1e-6 and (kq.x >= san - 1e-6).all() and (kq.x <= tran + 1e-6).all()
                  and all(r["fun"](kq.x) >= -1e-6 for r in rb if r["type"] == "ineq"))
        so_hoi_tu += int(hop_le)
        if hop_le and (tot is None or kq.fun < tot.fun - 1e-12):
            tot = kq
    if tot is None:  # không điểm nào hội tụ: dùng chia đều và ghi nhận
        return np.full(n, 1 / n), {"hoi_tu": False, "so_diem_hoi_tu": 0, "so_diem": len(diem)}
    w = np.clip(tot.x, san, tran)
    return w / w.sum(), {"hoi_tu": True, "so_diem_hoi_tu": so_hoi_tu, "so_diem": len(diem)}


def gmv_giai_tich(cov: pd.DataFrame) -> np.ndarray:
    """Nghiệm giải tích GMV không ràng buộc: w = Σ⁻¹1 / (1ᵀΣ⁻¹1)."""
    x = np.linalg.solve(cov.values, np.ones(len(cov)))
    return x / x.sum()


def tiep_tuyen_giai_tich(mu: pd.Series, cov: pd.DataFrame, rf: float) -> np.ndarray:
    """Nghiệm giải tích danh mục tiếp tuyến không ràng buộc: w ∝ Σ⁻¹(μ − Rf)."""
    x = np.linalg.solve(cov.values, mu.values - rf)
    return x / x.sum()


def ba_phuong_an(mu: pd.Series, cov: pd.DataFrame, rf: float, p: dict, nganh: pd.Series | None = None) -> tuple[pd.DataFrame, dict]:
    """Tỷ trọng 3 cách: chia đều, GMV, Sharpe cao nhất (cùng ràng buộc). Trả (bảng tỷ trọng, thông tin hội tụ)."""
    n, C, m = len(mu), cov.values, mu.values
    rb = rang_buoc_nganh(nganh, p.get("tran_nganh"))
    w_gmv, h1 = toi_uu(lambda w: w @ C @ w, n, p["san"], p["tran"], p["so_diem_xuat_phat"], p["seed"], rb)
    w_sh, h2 = toi_uu(lambda w: -(w @ m - rf) / np.sqrt(w @ C @ w), n, p["san"], p["tran"], p["so_diem_xuat_phat"], p["seed"], rb)
    bang = pd.DataFrame({"Chia đều": np.full(n, 1 / n), "Rủi ro thấp nhất": w_gmv, "Sharpe cao nhất": w_sh}, index=mu.index)
    return bang, {"Rủi ro thấp nhất": h1, "Sharpe cao nhất": h2}


# ------------------------------------------------------------------ giải thích
def dong_gop_rui_ro(w: np.ndarray, cov: pd.DataFrame) -> pd.Series:
    """Đóng góp rủi ro từng mã = w_i·(Σw)_i / σ_p² (tổng = 100%)."""
    sw = cov.values @ w
    return pd.Series(w * sw / (w @ sw), index=cov.index)


def so_ma_hieu_dung(w: np.ndarray) -> float:
    """Số mã hiệu dụng = 1 / Σw²."""
    return float(1 / np.sum(np.asarray(w) ** 2))


def ty_so_da_dang_hoa(w: np.ndarray, cov: pd.DataFrame) -> float:
    """Tỷ số đa dạng hoá = Σ w_i σ_i / σ_p (> 1 nghĩa là đa dạng hoá giảm rủi ro)."""
    return float(w @ np.sqrt(np.diag(cov.values)) / np.sqrt(w @ cov.values @ w))


def sharpe_can_bien(w: np.ndarray, mu: pd.Series, cov: pd.DataFrame, rf: float) -> pd.Series:
    """Đóng góp Sharpe cận biên ∂S/∂w_i = [(μ_i − Rf) − S·(Σw)_i/σ_p] / σ_p."""
    sp = np.sqrt(w @ cov.values @ w)
    s = (w @ mu.values - rf) / sp
    return pd.Series(((mu.values - rf) - s * (cov.values @ w) / sp) / sp, index=mu.index)


def rang_buoc_cham(w: pd.Series, san: float, tran: float, dung_sai: float = 1e-4) -> pd.Series:
    """Ràng buộc đang CHẠM của từng mã: "trần", "sàn" hoặc ""."""
    return pd.Series(np.where(w >= tran - dung_sai, "trần", np.where(w <= san + dung_sai, "sàn", "")), index=w.index)


def tuong_quan_voi_phan_con_lai(x: pd.DataFrame, w: pd.Series) -> pd.Series:
    """Tương quan lợi suất mỗi mã với danh mục gồm các mã còn lại (theo tỷ trọng, chuẩn hoá lại)."""
    kq = {}
    for c in x.columns:
        con = w.drop(c)
        kq[c] = float(np.corrcoef(x[c], x[con.index] @ (con / con.sum()))[0, 1]) if con.sum() > 0 else np.nan
    return pd.Series(kq)


def giai_thich(w: pd.Series, kq: dict, rf: float, san: float, tran: float) -> pd.DataFrame:
    """Bảng giải thích từng mã: tỷ trọng, μ, σ, beta, đóng góp rủi ro, Sharpe cận biên, tương quan với phần còn lại, ràng buộc chạm."""
    mu, cov, wv = kq["mu"], kq["cov"], w.values
    return pd.DataFrame({"ty_trong": w, "mu_nam": mu, "sigma_nam": np.sqrt(np.diag(cov.values)), "beta": kq["beta"].reindex(w.index),
                         "dong_gop_rui_ro": dong_gop_rui_ro(wv, cov), "sharpe_can_bien": sharpe_can_bien(wv, mu, cov, rf),
                         "tuong_quan_phan_con_lai": tuong_quan_voi_phan_con_lai(kq["x"], w),
                         "rang_buoc_cham": rang_buoc_cham(w, san, tran)})


def duong_bien(mu: pd.Series, cov: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Đường biên hiệu quả: mỗi mức lợi suất mục tiêu (từ GMV tới μ lớn nhất khả thi) tìm rủi ro nhỏ nhất cùng ràng buộc."""
    C, m, n = cov.values, mu.values, len(mu)
    w0, _ = toi_uu(lambda w: w @ C @ w, n, p["san"], p["tran"], 1, p["seed"])
    w1, _ = toi_uu(lambda w: -(w @ m), n, p["san"], p["tran"], 1, p["seed"])
    rows = []
    for r in np.linspace(float(w0 @ m), float(w1 @ m), p["so_diem_duong_bien"]):
        w, tt = toi_uu(lambda w: w @ C @ w, n, p["san"], p["tran"], 1, p["seed"], [{"type": "eq", "fun": lambda w, r=r: w @ m - r}])
        if tt["hoi_tu"]:
            rows.append({"loi_suat": float(w @ m), "do_lech": float(np.sqrt(w @ C @ w))})
    return pd.DataFrame(rows)


def bootstrap_ty_trong(x: pd.DataFrame, r_tt: pd.Series, rf: float, p: dict, phuong_an: str, nganh: pd.Series | None = None) -> pd.DataFrame:
    """Độ ổn định tỷ trọng: lấy mẫu lại các THÁNG có hoàn lại `so_lan_bootstrap` lần (seed cố định; lấy theo cặp mã–VN-Index),
    ước lượng và tối ưu lại. Trả bảng (lần × mã)."""
    rng = np.random.default_rng(p["seed"])
    m_goc = r_tt.reindex(x.index).to_numpy(dtype=float)
    rows = []
    for _ in range(p["so_lan_bootstrap"]):
        idx = rng.integers(0, len(x), len(x))
        xb = pd.DataFrame(x.values[idx], columns=x.columns)
        mb = pd.Series(m_goc[idx])
        mu, _ = uoc_luong_mu(xb, mb, rf, p["che_do_mu"], p["lambda_thu_hep"])
        if phuong_an == "Chia đều":
            rows.append(np.full(len(mu), 1 / len(mu)))
            continue
        bang, _ = ba_phuong_an(mu, uoc_luong_sigma(xb, p["che_do_sigma"]), rf, {**p, "so_diem_xuat_phat": 1}, nganh)
        rows.append(bang[phuong_an].values)
    return pd.DataFrame(rows, columns=x.columns)


def xay_danh_muc(ls: pd.DataFrame, r_tt: pd.Series, rf: float, p: dict, nganh: pd.Series | None = None) -> dict:
    """Trọn bước 5: cửa sổ ước lượng → μ, Σ → 3 phương án → hiệu suất kỳ vọng. ls: tháng × N mã (tới tháng ước lượng)."""
    x = cua_so_uoc_luong(ls.tail(p["cua_so_thang"]), p["so_thang_uoc_luong_toi_thieu"])
    mu, beta = uoc_luong_mu(x, r_tt, rf, p["che_do_mu"], p["lambda_thu_hep"])
    cov = uoc_luong_sigma(x, p["che_do_sigma"])
    ty_trong, hoi_tu = ba_phuong_an(mu, cov, rf, p, nganh)
    hs = pd.DataFrame({k: {**hieu_suat(ty_trong[k].values, mu, cov, rf), "so_ma_hieu_dung": so_ma_hieu_dung(ty_trong[k].values),
                           "ty_so_da_dang_hoa": ty_so_da_dang_hoa(ty_trong[k].values, cov)} for k in ty_trong}).T
    return {"x": x, "mu": mu, "cov": cov, "beta": beta, "ty_trong": ty_trong, "hieu_suat": hs, "hoi_tu": hoi_tu,
            "so_thang_uoc_luong": len(x), "thang_uoc_luong": (str(x.index.min()), str(x.index.max()))}


# ------------------------------------------------------------------ lệnh mua
def quy_doi_lo(ty_trong: pd.Series, gia: pd.Series, von: float, lo: int) -> tuple[pd.DataFrame, float]:
    """Số cổ phiếu = vốn × tỷ trọng ÷ giá, làm tròn xuống bội `lo`; tiền lẻ mua thêm từng lô cho mã đang THIẾU NHIỀU NHẤT
    (giá trị mục tiêu − giá trị thực) trong các mã còn đủ tiền mua một lô, tới khi không mua thêm được lô nào.
    Chưa tính phí. Trả (bảng lệnh, tiền mặt còn lại)."""
    muc_tieu = von * ty_trong
    so_cp = (np.floor(muc_tieu / gia / lo) * lo).astype(int)
    con = von - float((so_cp * gia).sum())
    while True:
        du_tien = gia * lo <= con + 1e-9
        if not du_tien.any():
            break
        ma = (muc_tieu - so_cp * gia)[du_tien].idxmax()
        so_cp[ma] += lo
        con -= float(gia[ma] * lo)
    bang = pd.DataFrame({"ty_trong_muc_tieu": ty_trong, "gia": gia, "so_cp": so_cp, "gia_tri": so_cp * gia})
    bang["ty_trong_thuc"] = bang["gia_tri"] / von
    return bang, con
