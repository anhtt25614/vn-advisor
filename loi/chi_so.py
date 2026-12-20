"""Chỉ số từng mã và BẢNG ĐẶC TRƯNG THEO THỜI ĐIỂM (nền móng chống nhìn trước).

Gồm: chỉ tiêu/chỉ số BCTC; phân tích cơ bản (thanh khoản, rủi ro, VaR, sụt giảm, TSSL đơn/log, kiểm định phi tuyến);
kỹ thuật (MA, RSI, ROC, biến động, OBV); CAPM (Sharpe, 1964) với sai số Newey-West (Newey & West, 1987) và hiệu chỉnh
Benjamini-Hochberg (1995); FCFF/FCFE MINH HOẠ; F-Score (Piotroski, 2000); Buffett định lượng (Hagstrom, 2013);
kiểm chứng điểm bằng lợi suất năm sau.

Quy ước bảng đặc trưng: dòng (tháng t, mã) chỉ chứa thông tin đã biết tại ĐẦU tháng t: giá/rủi ro tới cuối tháng t−1,
BCTC năm N chỉ dùng từ tháng 5 năm N+1.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.stattools import durbin_watson, jarque_bera

# =================================================================== BCTC -> chỉ tiêu, chỉ số
MO_HINH_PHI_TAI_CHINH = (1, 2, 3)   # VNDirect: 1 cân đối, 2 kết quả kinh doanh, 3 lưu chuyển tiền tệ
CHI_TIEU = {
    "tts": 12700, "tong_nguon_von": 14400, "npt": 13000, "vcsh": 14000, "nci_trong_vcsh": 14240,
    "nci_ngoai_vcsh": 15000, "tsnh": 11000, "nnh": 13100, "vay_nh": 13110, "vay_dh": 13340, "von_gop": 14110,
    "tien": 11100, "dt_thuan": 21001, "gia_von": 22100, "ln_gop": 23100, "lntt": 23800, "lai_vay": 22510,
    "lnst": 23003, "lnst_me": 23000, "cfo": 32000, "cfi": 33000, "cff": 34000, "lc_thuan": 35000,
    "tien_dau_ky": 36000, "anh_huong_ty_gia": 36100, "tien_cuoi_ky": 37000, "khau_hao": 22230, "capex": 32100,
}


def bang_chi_tieu(bctc: pd.DataFrame) -> pd.DataFrame:
    """Bảng rộng (ma, nam) × chỉ tiêu cho doanh nghiệp phi tài chính."""
    d = bctc[bctc["mo_hinh"].isin(MO_HINH_PHI_TAI_CHINH) & bctc["ma_chi_tieu"].isin(CHI_TIEU.values())]
    rong = d.pivot_table(index=["ma", "nam"], columns="ma_chi_tieu", values="gia_tri", aggfunc="last")
    rong = rong.rename(columns={v: k for k, v in CHI_TIEU.items()})
    for k in CHI_TIEU:
        if k not in rong:
            rong[k] = np.nan
    return rong[list(CHI_TIEU)].reset_index()


def _chia(a: pd.Series, b: pd.Series) -> pd.Series:
    """Phép chia an toàn: mẫu ≤ 0 hoặc thiếu -> NaN."""
    return a / b.where(b > 0)


def tinh_chi_so(ct: pd.DataFrame, menh_gia: float = 10000) -> pd.DataFrame:
    """Chỉ số tài chính từng (mã, năm). ROA dùng tổng tài sản ĐẦU năm như Piotroski (2000);
    ROE = LNST công ty mẹ / vốn chủ công ty mẹ bình quân."""
    d = ct.sort_values(["ma", "nam"]).copy()
    g = d.groupby("ma")
    lien_tuc = g["nam"].diff() == 1
    truoc = lambda c: g[c].shift(1).where(lien_tuc)
    d["tts_dau"] = truoc("tts")
    d["vcsh_me"] = d["vcsh"] - d["nci_trong_vcsh"].fillna(0)
    d["vcsh_me_bq"] = (d["vcsh_me"] + truoc("vcsh_me")) / 2
    d["roa"] = _chia(d["lnst"], d["tts_dau"])
    d["roe"] = _chia(d["lnst_me"], d["vcsh_me_bq"])
    d["cfo_ta"] = _chia(d["cfo"], d["tts_dau"])
    d["don_bay"] = _chia(d["vay_dh"].fillna(0), (d["tts"] + d["tts_dau"]) / 2)
    d["thanh_toan"] = _chia(d["tsnh"], d["nnh"])
    d["bien_gop"] = _chia(d["ln_gop"], d["dt_thuan"])
    d["vong_quay"] = _chia(d["dt_thuan"], d["tts_dau"])
    d["no_tren_ts"] = _chia(d["npt"], d["tts"])
    d["so_cp_xap_xi"] = d["von_gop"] / menh_gia            # XẤP XỈ: vốn góp / mệnh giá
    d["tang_truong_dt"] = _chia(d["dt_thuan"], truoc("dt_thuan")) - 1
    d["d_roa"] = d["roa"] - truoc("roa")
    return d


# =================================================================== F-Score (Piotroski, 2000)
TIN_HIEU = {
    "f1_roa_duong": "ROA > 0",
    "f2_cfo_duong": "CFO/Tổng tài sản > 0",
    "f3_roa_tang": "ΔROA > 0",
    "f4_cfo_lon_hon_roa": "CFO/Tổng tài sản > ROA (chất lượng lợi nhuận)",
    "f5_don_bay_giam": "Δ Đòn bẩy (vay dài hạn/TTS bình quân) < 0",
    "f6_thanh_toan_tang": "Δ Hệ số thanh toán hiện hành > 0",
    "f7_khong_phat_hanh": "Không phát hành thêm cổ phiếu (Δ vốn góp/10.000 ≤ 0, XẤP XỈ)",
    "f8_bien_gop_tang": "Δ Biên lợi nhuận gộp > 0",
    "f9_vong_quay_tang": "Δ Vòng quay tài sản > 0",
}


def _so_sanh(dk: pd.Series, *cac_cot: pd.Series) -> pd.Series:
    """Điều kiện -> 1/0; NaN nếu thiếu dữ liệu đầu vào (tín hiệu không chấm được)."""
    thieu = pd.concat(cac_cot, axis=1).isna().any(axis=1)
    return dk.astype(float).where(~thieu)


def tinh_fscore(cs: pd.DataFrame, loai_ma: set, loai_ma_nam: set, nam_bo_bien_gop: set, so_tin_hieu_toi_thieu: int) -> pd.DataFrame:
    """Chấm 9 tín hiệu cho từng (mã, năm); năm đầu mỗi mã bị bỏ. Tín hiệu không tính được thì LOẠI và quy đổi theo
    tỷ lệ trên số tín hiệu chấm được. loai_ma: mã tài chính; loai_ma_nam: (mã, năm) bị chặn; nam_bo_bien_gop: bỏ f8."""
    d = cs[~cs["ma"].isin(loai_ma)].sort_values(["ma", "nam"]).copy()
    g = d.groupby("ma")
    lien = g["nam"].diff() == 1
    tr = lambda c: g[c].shift(1).where(lien)
    f = pd.DataFrame({"ma": d["ma"], "nam": d["nam"]})
    f["f1_roa_duong"] = _so_sanh(d["roa"] > 0, d["roa"])
    f["f2_cfo_duong"] = _so_sanh(d["cfo_ta"] > 0, d["cfo_ta"])
    f["f3_roa_tang"] = _so_sanh(d["roa"] > tr("roa"), d["roa"], tr("roa"))
    f["f4_cfo_lon_hon_roa"] = _so_sanh(d["cfo_ta"] > d["roa"], d["cfo_ta"], d["roa"])
    f["f5_don_bay_giam"] = _so_sanh(d["don_bay"] < tr("don_bay"), d["don_bay"], tr("don_bay"))
    f["f6_thanh_toan_tang"] = _so_sanh(d["thanh_toan"] > tr("thanh_toan"), d["thanh_toan"], tr("thanh_toan"))
    f["f7_khong_phat_hanh"] = _so_sanh(d["so_cp_xap_xi"] <= tr("so_cp_xap_xi"), d["so_cp_xap_xi"], tr("so_cp_xap_xi"))
    f["f8_bien_gop_tang"] = _so_sanh(d["bien_gop"] > tr("bien_gop"), d["bien_gop"], tr("bien_gop"))
    f["f9_vong_quay_tang"] = _so_sanh(d["vong_quay"] > tr("vong_quay"), d["vong_quay"], tr("vong_quay"))
    f.loc[f["nam"].isin(nam_bo_bien_gop), "f8_bien_gop_tang"] = np.nan
    chan = pd.Series([(m, n) in loai_ma_nam for m, n in zip(f["ma"], f["nam"])], index=f.index)
    f.loc[chan, list(TIN_HIEU)] = np.nan
    f["so_tin_hieu"] = f[list(TIN_HIEU)].notna().sum(axis=1)
    f["diem"] = f[list(TIN_HIEU)].sum(axis=1, min_count=1)
    f["ty_le"] = (f["diem"] / f["so_tin_hieu"]).where(f["so_tin_hieu"] >= so_tin_hieu_toi_thieu)
    f["diem_quy_doi_9"] = f["ty_le"] * 9
    return f[f["ty_le"].notna()].reset_index(drop=True)


# =================================================================== Buffett định lượng (Hagstrom, 2013)
def them_lich_su(cs: pd.DataFrame, so_nam: int) -> pd.DataFrame:
    """ROE bình quân/thấp nhất `so_nam` năm (đủ năm liền mới tính), σROA (≥ 3 năm), trung vị và phân vị σROA theo năm."""
    d = cs.sort_values(["ma", "nam"]).copy()
    g = d.groupby("ma")
    d["roe_tb5"] = g["roe"].transform(lambda s: s.rolling(so_nam, min_periods=so_nam).mean())
    d["roe_min5"] = g["roe"].transform(lambda s: s.rolling(so_nam, min_periods=so_nam).min())
    d["sigma_roa"] = g["roa"].transform(lambda s: s.rolling(so_nam, min_periods=3).std())
    d["sigma_roa_trung_vi_nam"] = d.groupby("nam")["sigma_roa"].transform("median")
    d["sigma_roa_phan_vi"] = d.groupby("nam")["sigma_roa"].rank(pct=True)
    d["roa_tren_sigma"] = d["roa"] / d["sigma_roa"].where(d["sigma_roa"] > 0)
    return d


def loc_buffett(d: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Bốn tiêu chí Buffett định lượng; đạt khi 4/4."""
    k = d.copy()
    k["b1_roe_tb5"] = k["roe_tb5"] >= p["roe_tb_toi_thieu"]
    k["b2_roe_min"] = k["roe_min5"] >= p["roe_nam_toi_thieu"]
    k["b3_no_ts"] = k["no_tren_ts"] <= p["no_tren_tai_san_toi_da"]
    k["b4_sigma_roa"] = k["sigma_roa"] <= k["sigma_roa_trung_vi_nam"]
    cot = ["b1_roe_tb5", "b2_roe_min", "b3_no_ts", "b4_sigma_roa"]
    k["so_tieu_chi_dat"] = k[cot].sum(axis=1)
    k["dat_buffett"] = k["so_tieu_chi_dat"] == 4
    return k


def loc_mo_rong(d: pd.DataFrame, p: dict) -> pd.Series:
    """Chiến lược Mở rộng: F-Score quy đổi ≥ ngưỡng, tăng trưởng doanh thu ≥ ngưỡng, σROA ≤ trung vị năm."""
    return ((d["fscore_ty_le"] >= p["fscore_ty_le_toi_thieu"] - 1e-9) & (d["tang_truong_dt"] >= p["tang_truong_dt_toi_thieu"])
            & (d["sigma_roa"] <= d["sigma_roa_trung_vi_nam"]))


# =================================================================== kiểm chứng điểm bằng lợi suất năm sau
def nam_bao_cao_kha_dung(thang: pd.Period, thang_cong_bo: int) -> int:
    """Năm BCTC mới nhất được dùng trong tháng `thang`: BCTC năm N dùng từ tháng `thang_cong_bo` năm N+1."""
    return thang.year - 1 if thang.month >= thang_cong_bo else thang.year - 2


def ls_nam_sau(gct: pd.DataFrame, nam_bc: int, thang_cong_bo: int) -> tuple[pd.Series, bool]:
    """Lợi suất nắm giữ 12 tháng từ cuối tháng (thang_cong_bo−1)/N+1. Mã ngừng giao dịch giữa kỳ dùng giá cuối cùng
    còn có (giảm thiên lệch sống sót). Trả (lợi suất, đủ 12 tháng?)."""
    dau = pd.Period(year=nam_bc + 1, month=thang_cong_bo, freq="M") - 1
    cuoi = dau + 12
    if dau not in gct.index:
        return pd.Series(dtype=float), False
    khung = gct.loc[dau:min(cuoi, gct.index.max())]
    p0 = khung.iloc[0]
    p1 = khung.iloc[1:].ffill().iloc[-1] if len(khung) > 1 else p0 * np.nan
    return (p1 / p0 - 1).dropna().astype(float), bool(cuoi <= gct.index.max())


def gan_nhom(ty_le: pd.Series, nguong_thap: float, nguong_cao: float) -> pd.Series:
    """Nhóm điểm: 1_thap (≤ nguong_thap), 3_cao (≥ nguong_cao), còn lại 2_giua."""
    return pd.Series(np.where(ty_le <= nguong_thap + 1e-9, "1_thap", np.where(ty_le >= nguong_cao - 1e-9, "3_cao", "2_giua")),
                     index=ty_le.index)


def kiem_chung(bang: pd.DataFrame, cot_nhom: str, nhom_cao: str, nhom_thap: str, cot_diem: str | None = None) -> dict:
    """Theo nhóm (từng năm và gộp): số quan sát, lợi suất bình quân, trung vị; Spearman điểm–lợi suất; Welch cao − thấp."""
    tk = lambda x: pd.Series({"so_qs": len(x), "ls_tb": x.mean(), "ls_trung_vi": x.median()})
    theo_nam = bang.groupby(["nam", cot_nhom])["ls_sau"].apply(tk).unstack().reset_index()
    gop = bang.groupby(cot_nhom)["ls_sau"].apply(tk).unstack().reset_index().assign(nam="Gộp")
    rows = []
    for nam, g in list(bang.groupby("nam")) + [("Gộp", bang)]:
        r = {"nam": nam, "so_qs": len(g)}
        if cot_diem and g[cot_diem].nunique() > 1:
            rho, p = stats.spearmanr(g[cot_diem].to_numpy(dtype=float), g["ls_sau"].to_numpy(dtype=float))
            r.update({"spearman": rho, "p_spearman": p})
        a = g.loc[g[cot_nhom] == nhom_cao, "ls_sau"].to_numpy(dtype=float)
        b = g.loc[g[cot_nhom] == nhom_thap, "ls_sau"].to_numpy(dtype=float)
        if len(a) >= 2 and len(b) >= 2:
            t, p = stats.ttest_ind(a, b, equal_var=False)
            r.update({"chenh_cao_thap": a.mean() - b.mean(), "t_welch": t, "p_welch": p})
        rows.append(r)
    kiem = pd.DataFrame(rows)
    rieng = kiem[kiem["nam"] != "Gộp"].dropna(subset=["chenh_cao_thap"]) if "chenh_cao_thap" in kiem else kiem.iloc[0:0]
    return {"theo_nhom": pd.concat([theo_nam, gop], ignore_index=True), "kiem_dinh": kiem,
            "so_nam_cao_hon_thap": int((rieng["chenh_cao_thap"] > 0).sum()) if len(rieng) else 0, "so_nam": int(len(rieng))}


# =================================================================== phân tích cơ bản
def thanh_khoan(gia_ma: pd.DataFrame, so_phien: list[int]) -> dict:
    """KLGD, GTGD bình quân N phiên; tỷ lệ phiên có giao dịch; chỉ báo XẤP XỈ khối lượng phiên tăng giá/tổng khối lượng
    (nguồn KHÔNG có sổ lệnh nên không có dư mua/dư bán thật)."""
    g = gia_ma.sort_values("ngay")
    kq = {}
    for n in so_phien:
        cuoi = g.tail(n)
        kq[f"klgd_tb_{n}"] = float(cuoi["volume"].mean())
        kq[f"gtgd_tb_{n}"] = float((cuoi["volume"] * cuoi["close"]).mean())
        kq[f"ty_le_phien_co_gd_{n}"] = float((cuoi["volume"] > 0).mean())
        tang = cuoi["close"].diff() > 0
        tong = cuoi["volume"].sum()
        kq[f"ty_le_kl_phien_tang_{n}_XAP_XI"] = float(cuoi.loc[tang, "volume"].sum() / tong) if tong > 0 else np.nan
    return kq


def sut_giam_toi_da(ls: pd.Series) -> float:
    """Sụt giảm lớn nhất (max drawdown) từ chuỗi lợi suất đơn."""
    gtri = (1 + ls.dropna()).cumprod()
    return float((gtri / gtri.cummax() - 1).min()) if len(gtri) else np.nan


def var_lich_su(ls: pd.Series, tin_cay: float) -> float:
    """VaR lịch sử = −phân vị (1 − tin cậy) của lợi suất (số dương = mức lỗ)."""
    return float(-np.nanpercentile(ls.dropna(), 100 * (1 - tin_cay)))


def var_tham_so(ls: pd.Series, z: float) -> float:
    """VaR tham số = −(μ − z·σ), z = 1,645 cho 95%."""
    x = ls.dropna()
    return float(-(x.mean() - z * x.std(ddof=1)))


def rui_ro_mot_ma(ls: pd.Series, tin_cay: float, z: float) -> dict:
    """Thống kê rủi ro – sinh lời của một chuỗi lợi suất tháng (năm hoá: ×12 và ×√12)."""
    x = ls.dropna()
    return {"so_thang": int(len(x)), "tb_thang": float(x.mean()), "do_lech_thang": float(x.std(ddof=1)),
            "tb_nam": float(x.mean() * 12), "do_lech_nam": float(x.std(ddof=1) * np.sqrt(12)),
            "var95_lich_su": var_lich_su(x, tin_cay), "var95_tham_so": var_tham_so(x, z), "sut_giam_toi_da": sut_giam_toi_da(x)}


def bang_rui_ro(ls: pd.DataFrame, tin_cay: float, z: float, so_thang_toi_thieu: int) -> pd.DataFrame:
    """Bảng rủi ro cho mọi mã có đủ số tháng."""
    return pd.DataFrame([{"ma": m, **rui_ro_mot_ma(ls[m], tin_cay, z)} for m in ls.columns
                         if ls[m].notna().sum() >= so_thang_toi_thieu])


def tssl_don(gia_mua: float, gia_ban: float, phi_mua: float = 0.0, phi_ban: float = 0.0, thue_ban: float = 0.001,
             co_tuc: float = 0.0) -> float:
    """TSSL đơn = (Giá bán − Giá mua − phí − thuế bán + cổ tức) / Giá mua; phí, thuế là tỷ lệ; cổ tức đồng/cổ phiếu."""
    return (gia_ban - gia_mua - (phi_mua * gia_mua + phi_ban * gia_ban) - thue_ban * gia_ban + co_tuc) / gia_mua


def tssl_log(gia_mua: float, gia_ban: float) -> float:
    """TSSL log = ln(Giá bán / Giá mua): cộng được theo thời gian."""
    return float(np.log(gia_ban / gia_mua))


def kiem_dinh_phi_tuyen(r_ma: pd.Series, r_tt: pd.Series, rf_thang: float) -> dict:
    """Hồi quy CAPM thêm (Rm − Rf)² và kiểm định Ramsey RESET (tuyến tính hay phi tuyến)."""
    d = pd.concat([r_ma - rf_thang, r_tt - rf_thang], axis=1, keys=["y", "x"]).dropna()
    if len(d) < 24:
        return {}
    m2 = sm.OLS(d["y"], sm.add_constant(pd.DataFrame({"x": d["x"], "x2": d["x"] ** 2}))).fit()
    m1 = sm.OLS(d["y"], sm.add_constant(d["x"])).fit()
    reset = linear_reset(m1, power=2, use_f=True)
    return {"he_so_x2": float(m2.params["x2"]), "p_x2": float(m2.pvalues["x2"]), "p_reset": float(reset.pvalue),
            "r2_tuyen_tinh": float(m1.rsquared), "r2_bac_hai": float(m2.rsquared)}


# =================================================================== kỹ thuật (phụ)
def ma(gia: pd.Series | pd.DataFrame, n: int):
    """Trung bình động đơn giản n phiên."""
    return gia.rolling(n, min_periods=n).mean()


def rsi(gia: pd.Series | pd.DataFrame, n: int = 14):
    """RSI kiểu Wilder: trung bình mũ hệ số 1/n của mức tăng và mức giảm."""
    d = gia.diff()
    tang = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    giam = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + tang / giam)


def roc(gia: pd.Series, n: int) -> pd.Series:
    """Tốc độ thay đổi giá n phiên (%)."""
    return (gia / gia.shift(n) - 1) * 100


def bien_dong_cuon(gia: pd.Series, n: int) -> pd.Series:
    """Độ lệch chuẩn lợi suất ngày cuộn n phiên, năm hoá √252."""
    return gia.pct_change().rolling(n).std() * np.sqrt(252)


def obv(gia: pd.Series, kl: pd.Series) -> pd.Series:
    """On-Balance Volume: cộng khối lượng phiên tăng, trừ phiên giảm."""
    return (np.sign(gia.diff()).fillna(0) * kl).cumsum()


def bang_ky_thuat(gia_ma: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Bảng chỉ báo kỹ thuật cho một mã."""
    g = gia_ma.sort_values("ngay").set_index("ngay")
    c, v = g["close"], g["volume"]
    kq = pd.DataFrame({"close": c, "volume": v})
    kq[f"ma{p['ma_ngan']}"] = ma(c, p["ma_ngan"])
    kq[f"ma{p['ma_dai']}"] = ma(c, p["ma_dai"])
    kq["rsi"] = rsi(c, p["rsi"])
    for n in p["roc"]:
        kq[f"roc{n}"] = roc(c, n)
    kq["bien_dong"] = bien_dong_cuon(c, p["bien_dong_cuon"])
    kq["obv"] = obv(c, v)
    kq["ma_kl"] = ma(v, p["ma_khoi_luong"])
    return kq


def dien_giai_ky_thuat(kq: pd.DataFrame, p: dict) -> list[str]:
    """Diễn giải TỰ SINH từ giá trị hiện tại (dòng cuối)."""
    r = kq.dropna(subset=["rsi"]).iloc[-1]
    n1, n2 = p["ma_ngan"], p["ma_dai"]
    ds = [f"RSI = {r['rsi']:.1f} > 70: vùng quá mua, KHÔNG phải tín hiệu bán tự động." if r["rsi"] > 70 else
          f"RSI = {r['rsi']:.1f} < 30: vùng quá bán, KHÔNG phải tín hiệu mua tự động." if r["rsi"] < 30 else
          f"RSI = {r['rsi']:.1f}: vùng trung tính (30–70)."]
    if pd.notna(r[f"ma{n2}"]):
        tren = r["close"] > r[f"ma{n2}"]
        ds.append(f"Giá {r['close']:,.0f} đồng nằm {'trên' if tren else 'dưới'} MA{n2} ({r[f'ma{n2}']:,.0f}): "
                  f"xu hướng trung hạn {'tăng' if tren else 'giảm'}.")
    if pd.notna(r[f"ma{n1}"]) and pd.notna(r[f"ma{n2}"]):
        ds.append(f"MA{n1} {'trên' if r[f'ma{n1}'] > r[f'ma{n2}'] else 'dưới'} MA{n2}.")
    for n in p["roc"]:
        ds.append(f"ROC{n} = {r[f'roc{n}']:+.1f}%: giá {'tăng' if r[f'roc{n}'] > 0 else 'giảm'} so với {n} phiên trước.")
    ds.append(f"Biến động {p['bien_dong_cuon']} phiên (năm hoá) = {r['bien_dong']:.1%}.")
    ds.append(f"Khối lượng phiên cuối {'cao hơn' if r['volume'] > r['ma_kl'] else 'thấp hơn'} trung bình {p['ma_khoi_luong']} phiên.")
    ds.append("Lưu ý: chỉ báo kỹ thuật có tín hiệu sai; đây là phần phụ, không dùng riêng để quyết định đầu tư dài hạn.")
    return ds


# =================================================================== CAPM (Sharpe, 1964)
def rf_thang(rf_nam: float) -> float:
    """Lãi suất phi rủi ro tháng = năm / 12."""
    return rf_nam / 12


def hoi_quy_capm(r_ma: pd.Series, r_tt: pd.Series, rf_t: float, tre_nw: int, so_thang_toi_thieu: int) -> dict:
    """R_i − Rf = α + β(R_m − Rf) + ε; sai số Newey-West; kiểm phần dư (trung bình, DW, JB, BP)."""
    d = pd.concat([r_ma - rf_t, r_tt - rf_t], axis=1, keys=["y", "x"]).dropna()
    if len(d) < so_thang_toi_thieu:
        return {}
    X = sm.add_constant(d["x"])
    m = sm.OLS(d["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": tre_nw})
    e = m.resid
    return {"so_thang": int(len(d)), "alpha_thang": float(m.params["const"]), "alpha_nam": float(m.params["const"] * 12),
            "beta": float(m.params["x"]), "p_alpha": float(m.pvalues["const"]), "p_beta": float(m.pvalues["x"]),
            "r2": float(m.rsquared), "sigma_rieng_nam": float(e.std(ddof=2) * np.sqrt(12)), "tb_phan_du": float(e.mean()),
            "durbin_watson": float(durbin_watson(e)), "p_jarque_bera": float(jarque_bera(e)[1]),
            "p_breusch_pagan": float(het_breuschpagan(e, X)[1]), "tb_ls_nam": float((d["y"] + rf_t).mean() * 12)}


def hieu_chinh_bh(p: pd.Series | np.ndarray, muc: float = 0.05) -> np.ndarray:
    """p-value hiệu chỉnh Benjamini-Hochberg (1995)."""
    return multipletests(np.asarray(p, dtype=float), alpha=muc, method="fdr_bh")[1]


def bang_capm(ls: pd.DataFrame, r_tt: pd.Series, rf_t: float, tre_nw: int, so_thang_toi_thieu: int, muc_y_nghia: float) -> pd.DataFrame:
    """Hồi quy cho mọi mã; p thô và p đã hiệu chỉnh BH; kết luận alpha."""
    b = pd.DataFrame([{"ma": m, **kq} for m in ls.columns if (kq := hoi_quy_capm(ls[m], r_tt, rf_t, tre_nw, so_thang_toi_thieu))])
    if b.empty:
        return b
    b["p_alpha_bh"] = hieu_chinh_bh(b["p_alpha"], muc_y_nghia)
    b["alpha_co_y_nghia_tho"] = b["p_alpha"] < muc_y_nghia
    b["alpha_co_y_nghia_bh"] = b["p_alpha_bh"] < muc_y_nghia
    b["vuot_troi"] = b["alpha_co_y_nghia_bh"] & (b["alpha_thang"] > 0)
    return b


def do_nhay_rf(ls: pd.DataFrame, r_tt: pd.Series, rf_nam: float, buoc: float, tre_nw: int, toi_thieu: int) -> pd.DataFrame:
    """Phép thử độ nhạy Rf ±buoc: beta, alpha năm trung vị, số mã alpha có ý nghĩa (thô, BH)."""
    rows = []
    for rf in [rf_nam - buoc, rf_nam, rf_nam + buoc]:
        b = bang_capm(ls, r_tt, rf_thang(rf), tre_nw, toi_thieu, 0.05)
        rows.append({"rf_nam": rf, "so_ma": len(b), "beta_trung_vi": float(b["beta"].median()),
                     "alpha_nam_trung_vi": float(b["alpha_nam"].median()),
                     "so_ma_alpha_y_nghia_tho": int(b["alpha_co_y_nghia_tho"].sum()),
                     "so_ma_alpha_y_nghia_bh": int(b["alpha_co_y_nghia_bh"].sum())})
    return pd.DataFrame(rows)


def duong_sml(rf_nam: float, ls_tt_nam: float, betas: np.ndarray) -> np.ndarray:
    """Đường SML: E(R) = Rf + β (E(Rm) − Rf)."""
    return rf_nam + np.asarray(betas) * (ls_tt_nam - rf_nam)


# =================================================================== FCFF/FCFE (MINH HOẠ – "Công ty ABC")
def fcff(ebit: float, thue: float, khau_hao: float, capex: float, d_von_luu_dong: float) -> float:
    """FCFF = EBIT(1−t) + khấu hao − CapEx − ΔVốn lưu động."""
    return ebit * (1 - thue) + khau_hao - capex - d_von_luu_dong


def fcfe(fcff_: float, lai_vay: float, thue: float, vay_rong: float) -> float:
    """FCFE = FCFF − lãi vay(1−t) + vay ròng."""
    return fcff_ - lai_vay * (1 - thue) + vay_rong


def gia_tri_hien_tai(dong_tien_0: float, g_dau: float, so_nam: int, g_dai: float, r: float) -> dict:
    """Chiết khấu dòng tiền tăng g_dau trong so_nam năm rồi giá trị cuối kỳ Gordon với g_dai."""
    if r <= g_dai:
        return {"pv_giai_doan_dau": np.nan, "pv_cuoi_ky": np.nan, "tong": np.nan, "ty_trong_cuoi_ky": np.nan}
    dt = [dong_tien_0 * (1 + g_dau) ** t for t in range(1, so_nam + 1)]
    pv = sum(x / (1 + r) ** t for t, x in enumerate(dt, 1))
    pv_tv = dt[-1] * (1 + g_dai) / (r - g_dai) / (1 + r) ** so_nam
    return {"pv_giai_doan_dau": pv, "pv_cuoi_ky": pv_tv, "tong": pv + pv_tv, "ty_trong_cuoi_ky": pv_tv / (pv + pv_tv)}


def dinh_gia_abc(p: dict) -> dict:
    """Định giá "Công ty ABC" (MINH HOẠ): FCFF chiết khấu WACC ra giá trị doanh nghiệp, trừ nợ ròng ra vốn chủ;
    FCFE chiết khấu re (CAPM) ra giá trị cổ phiếu."""
    ff = fcff(p["ebit"], p["thue"], p["khau_hao"], p["capex"], p["d_von_luu_dong"])
    fe = fcfe(ff, p["lai_vay"], p["thue"], p["vay_rong"])
    re = p["rf"] + p["beta"] * p["phan_bu_thi_truong"]
    dn = gia_tri_hien_tai(ff, p["g_dau"], p["so_nam"], p["g_dai"], p["wacc"])
    vc_fe = gia_tri_hien_tai(fe, p["g_dau"], p["so_nam"], p["g_dai"], re)
    return {"fcff_0": ff, "fcfe_0": fe, "re": re, "gia_tri_doanh_nghiep": dn["tong"], "ty_trong_cuoi_ky_fcff": dn["ty_trong_cuoi_ky"],
            "gia_tri_von_chu_tu_fcff": dn["tong"] - p["no_rong"], "gia_moi_cp_tu_fcff": (dn["tong"] - p["no_rong"]) / p["so_cp"],
            "gia_tri_von_chu_tu_fcfe": vc_fe["tong"], "gia_moi_cp_tu_fcfe": vc_fe["tong"] / p["so_cp"],
            "nhan": "MINH HOẠ – doanh nghiệp giả định"}


def bang_do_nhay_dinh_gia(p: dict) -> pd.DataFrame:
    """Giá mỗi cổ phiếu (FCFF, MINH HOẠ) theo lưới g dài hạn × WACC."""
    ff = fcff(p["ebit"], p["thue"], p["khau_hao"], p["capex"], p["d_von_luu_dong"])
    return pd.DataFrame({f"g={g:.1%}": {f"WACC={r:.1%}": (gia_tri_hien_tai(ff, p["g_dau"], p["so_nam"], g, r)["tong"] - p["no_rong"]) / p["so_cp"]
                                        for r in p["luoi_r"]} for g in p["luoi_g"]}).T


# =================================================================== bảng đặc trưng theo thời điểm
def _cuoi_thang_ngay(rong: pd.DataFrame) -> pd.DataFrame:
    """Lấy dòng phiên cuối mỗi tháng của bảng ngày × mã; index -> Period tháng."""
    x = rong.groupby(rong.index.to_period("M")).last()
    x.index.name = "thang"
    return x


def dac_trung_gia_ngay(gia: pd.DataFrame, p_kt: dict, so_phien_gt: int, ngay_ngung: int = 30) -> dict[str, pd.DataFrame]:
    """Từ giá ngày (mọi mã): GTGD bình quân cuộn, giá/MA50, RSI tại phiên cuối mỗi tháng (tháng × mã).
    Mã không có phiên nào trong `ngay_ngung` ngày cuối tháng thì GTGD = 0 (đã ngừng giao dịch)."""
    close = gia.pivot_table(index="ngay", columns="ma", values="close", aggfunc="last").sort_index().astype("float32")
    gt = (gia.assign(gt=gia["close"] * gia["volume"])
          .pivot_table(index="ngay", columns="ma", values="gt", aggfunc="last").reindex(index=close.index, columns=close.columns))
    gt_bq = gt.rolling(so_phien_gt, min_periods=max(5, so_phien_gt // 3)).mean()
    # ngày giao dịch gần nhất của từng mã (tính tới mỗi phiên), để nhận biết mã đã ngừng giao dịch
    so_ngay_lich = (close.index - close.index[0]).days.to_numpy(dtype="float32")[:, None]
    ngay_gd_cuoi = pd.DataFrame(np.where((gt > 0).to_numpy(), so_ngay_lich, np.nan), index=gt.index, columns=gt.columns).ffill()
    con_gd = (so_ngay_lich - ngay_gd_cuoi.to_numpy()) <= ngay_ngung
    gt_bq = gt_bq.where(con_gd, 0.0).fillna(0.0)
    c = close.ffill(limit=5)
    m50 = ma(c, p_kt["ma_dai"])
    return {"gtgd_60": _cuoi_thang_ngay(gt_bq).astype("float32"),
            "gia_tren_ma50": _cuoi_thang_ngay((c > m50).astype("float32").where(m50.notna())),
            "rsi14": _cuoi_thang_ngay(rsi(c, p_kt["rsi"])).astype("float32"),
            "gia_cuoi": _cuoi_thang_ngay(c).astype("float32")}


def dac_trung_loi_suat(ls: pd.DataFrame, r_tt: pd.Series, rf_t: float, cua_so: int = 36, toi_thieu: int = 24) -> dict[str, pd.DataFrame]:
    """Chỉ số rủi ro/lợi suất cuộn tới CUỐI tháng (tháng × mã): σ năm, Sharpe, beta, alpha năm (OLS đơn giản), lợi suất
    bình quân năm, sụt giảm lớn nhất trong cửa sổ, động lượng 12-1 (Jegadeesh & Titman, 1993), số tháng có lợi suất."""
    m = r_tt.reindex(ls.index)
    tb = ls.rolling(cua_so, min_periods=toi_thieu).mean()
    sd = ls.rolling(cua_so, min_periods=toi_thieu).std()
    var_m = m.rolling(cua_so, min_periods=toi_thieu).var()
    cov = pd.DataFrame({c: ls[c].rolling(cua_so, min_periods=toi_thieu).cov(m) for c in ls.columns}, index=ls.index)
    beta = cov.div(var_m, axis=0)
    tb_m = m.rolling(cua_so, min_periods=toi_thieu).mean()
    alpha = (tb - rf_t) - beta.mul(tb_m - rf_t, axis=0)
    dl = np.expm1(np.log1p(ls).shift(1).rolling(11, min_periods=9).sum())   # tháng t−11 .. t−1 (bỏ tháng t)
    # sụt giảm lớn nhất trong cửa sổ: tháng thiếu coi như lợi suất 0
    X = np.log1p(ls.fillna(0).values)
    sg = np.full(X.shape, np.nan)
    for i in range(len(X)):
        w = X[max(0, i - cua_so + 1):i + 1]
        cum = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(w, axis=0)])
        sg[i] = np.expm1((cum - np.maximum.accumulate(cum, axis=0)).min(axis=0))
    so_thang = ls.notna().cumsum()
    sg = pd.DataFrame(sg, index=ls.index, columns=ls.columns).where(ls.notna().rolling(cua_so, min_periods=1).sum() >= toi_thieu)
    return {"sigma_nam_36": (sd * np.sqrt(12)), "sharpe_36": ((tb - rf_t) / sd * np.sqrt(12)), "beta_36": beta,
            "alpha_nam_36": alpha * 12, "tb_nam_36": tb * 12, "sut_giam_36": sg, "dong_luong_12_1": dl,
            "ls_thang": ls, "so_thang_ls": so_thang}


def bang_dac_trung(ls: pd.DataFrame, r_tt: pd.Series, gia_thang: dict, cs_nam: pd.DataFrame, rf_t: float,
                   thang_cong_bo: int, cua_so: int, toi_thieu: int) -> pd.DataFrame:
    """Bảng dài (thang, ma): dòng tháng t dùng giá/rủi ro tới cuối t−1 (dịch 1 tháng) và BCTC năm được phép dùng ở t.
    cs_nam: (ma, nam, các chỉ số BCTC đã tính lịch sử, F-Score, Buffett). Thêm một tháng "hiện tại" sau tháng cuối."""
    khung = {**dac_trung_loi_suat(ls, r_tt, rf_t, cua_so, toi_thieu), **gia_thang}
    cac_thang = pd.period_range(ls.index.min() + 1, ls.index.max() + 1, freq="M")
    cac_ma = ls.columns
    phan = {}
    for ten, df in khung.items():
        x = df.reindex(columns=cac_ma)
        x = x.reindex(pd.period_range(x.index.min(), ls.index.max(), freq="M"))
        x = x.shift(1, freq="M") if isinstance(x.index, pd.PeriodIndex) else x
        phan[ten] = x.reindex(cac_thang).astype("float32").stack(future_stack=True)
    dai = pd.DataFrame(phan)
    dai.index.names = ["thang", "ma"]
    dai = dai.reset_index()
    dai["nam_bctc"] = [nam_bao_cao_kha_dung(t, thang_cong_bo) for t in dai["thang"]]
    dai = dai.merge(cs_nam.rename(columns={"nam": "nam_bctc"}), on=["ma", "nam_bctc"], how="left")
    so = [c for c in dai.columns if c not in ("thang", "ma", "nam_bctc") and pd.api.types.is_float_dtype(dai[c])]
    dai[so] = dai[so].astype("float32")
    return dai
