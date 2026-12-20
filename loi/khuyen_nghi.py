"""Robot khuyến nghị bằng LUẬT minh bạch (tham số trong cau_hinh.yaml, KHÔNG chỉnh theo kết quả).

Đọc bảng đặc trưng theo thời điểm của tháng t (thông tin tới cuối t−1):
(1) thanh khoản ≥ ngưỡng [bắt buộc]; (2) F-Score ≥ 7/9 quy đổi; (3) đạt Buffett 4/4;
(4) beta ≤ 1,3 và Sharpe 36 tháng ≥ Sharpe VN-Index; (5) giá > MA50 và RSI < 70; (6) công tắc M bật (VN-Index > MA10 tháng).
Mua: đạt (1), (6) và ≥ 3 trong (2)–(5); Tránh: không đạt (1) hoặc F-Score ≤ 2/9 quy đổi; còn lại Giữ.
Doanh nghiệp tài chính: (2), (3) "không áp dụng"; ngưỡng Mua quy đổi theo số điều kiện áp dụng được (3/4 × số áp dụng, làm tròn lên).
"""
import math

import numpy as np
import pandas as pd

CANH_BAO = "Ứng dụng phục vụ học tập, dựa trên dữ liệu quá khứ, không phải khuyến nghị đầu tư."
TEN_DK = {"dk1_thanh_khoan": "(1) Thanh khoản ≥ ngưỡng [bắt buộc]", "dk2_fscore": "(2) F-Score ≥ 7/9 (quy đổi)",
          "dk3_buffett": "(3) Đạt Buffett 4/4", "dk4_beta_sharpe": "(4) Beta ≤ 1,3 và Sharpe 36T ≥ Sharpe VN-Index",
          "dk5_ky_thuat": "(5) Giá > MA50 và RSI < 70", "dk6_cong_tac_m": "(6) Công tắc M bật (VN-Index > MA10 tháng)"}
TUY_CHON = ["dk2_fscore", "dk3_buffett", "dk4_beta_sharpe", "dk5_ky_thuat"]


def cong_tac_m(chi_so: pd.DataFrame, thang: pd.Period, so_thang: int) -> dict:
    """Công tắc thị trường tại đầu tháng `thang`: VN-Index cuối tháng t−1 so với MA `so_thang` tháng của giá cuối tháng."""
    g = chi_so[chi_so["ma"] == "VNINDEX"].set_index("ngay")["close"]
    ct = g.groupby(g.index.to_period("M")).last()
    ct = ct[ct.index <= thang - 1]
    ma = ct.rolling(so_thang, min_periods=so_thang).mean()
    if ma.dropna().empty:
        return {"bat": False, "vnindex": np.nan, "ma": np.nan, "thang_du_lieu": None}
    return {"bat": bool(ct.iloc[-1] > ma.iloc[-1]), "vnindex": float(ct.iloc[-1]), "ma": float(ma.iloc[-1]),
            "thang_du_lieu": str(ct.index[-1])}


def lich_su_cong_tac_m(chi_so: pd.DataFrame, so_thang: int) -> pd.DataFrame:
    """Trạng thái công tắc M ở đầu MỖI tháng t (dựa trên VN-Index cuối t−1 so với MA `so_thang` tháng) và lợi suất VN-Index trong tháng t.

    Không nhìn trước: quyết định bật/tắt cho tháng t chỉ dùng giá tới cuối tháng t−1."""
    g = chi_so[chi_so["ma"] == "VNINDEX"].set_index("ngay")["close"]
    ct = g.groupby(g.index.to_period("M")).last()
    ma = ct.rolling(so_thang, min_periods=so_thang).mean()
    d = pd.DataFrame({"vnindex_cuoi_thang_truoc": ct.shift(1), "ma_thang_truoc": ma.shift(1), "ls_vnindex_thang": ct.pct_change()})
    d = d.dropna(subset=["ma_thang_truoc", "ls_vnindex_thang"])
    d["bat"] = d["vnindex_cuoi_thang_truoc"] > d["ma_thang_truoc"]
    d.index.name = "thang"
    return d.reset_index().assign(thang=lambda x: x["thang"].astype(str))


def kiem_chung_cong_tac_m(ls: pd.DataFrame, rf_thang: float) -> dict:
    """So sánh 'giữ VN-Index khi M bật, giữ tiền gửi (Rf) khi M tắt' với 'mua và giữ VN-Index' trên cùng các tháng.

    Đây là phép thử duy nhất (MA cố định theo đề bài), không dò tham số. VN-Index là chỉ số giá (không gồm cổ tức)."""
    from scipy import stats
    bat = ls["bat"].astype(bool)
    r_mg = ls["ls_vnindex_thang"]
    r_m = np.where(bat, r_mg, rf_thang)

    def chi_tieu(r) -> dict:
        r = pd.Series(r)
        gt = (1 + r).cumprod()
        nam = len(r) / 12
        return {"cagr": float(gt.iloc[-1] ** (1 / nam) - 1), "sharpe": float((r.mean() - rf_thang) / r.std(ddof=1) * np.sqrt(12)),
                "sut_giam_lon_nhat": float((gt / gt.cummax() - 1).min()), "gia_tri_1_dong": float(gt.iloc[-1])}
    khi_bat, khi_tat = r_mg[bat], r_mg[~bat]
    p = float(stats.ttest_ind(khi_bat, khi_tat, equal_var=False).pvalue) if len(khi_tat) > 1 and len(khi_bat) > 1 else np.nan
    return {"thang_dau": ls["thang"].iloc[0], "thang_cuoi": ls["thang"].iloc[-1], "so_thang": int(len(ls)),
            "so_thang_bat": int(bat.sum()), "ty_le_bat": float(bat.mean()), "so_lan_doi_trang_thai": int((bat != bat.shift()).sum() - 1),
            "ls_tb_thang_khi_bat": float(khi_bat.mean()), "ls_tb_thang_khi_tat": float(khi_tat.mean()), "p_welch_bat_vs_tat": p,
            "theo_cong_tac_m": chi_tieu(r_m), "mua_va_giu_vnindex": chi_tieu(r_mg)}


def sharpe_vnindex(r_tt: pd.Series, thang: pd.Period, cua_so: int, rf_t: float) -> float:
    """Sharpe năm hoá của VN-Index trong `cua_so` tháng tới t−1 (cùng cách tính với sharpe_36 của từng mã)."""
    m = r_tt[r_tt.index <= thang - 1].tail(cua_so)
    return float((m.mean() - rf_t) / m.std(ddof=1) * np.sqrt(12))


def bang_dieu_kien(b: pd.DataFrame, m_bat: bool, sharpe_tt: float, p: dict, nguong_gt: float) -> pd.DataFrame:
    """Đánh giá 6 điều kiện cho mọi mã trong bảng đặc trưng một tháng. Giá trị: True/False/NaN (không áp dụng)."""
    b = b.copy()
    tc = b["la_tai_chinh"].astype(bool)
    b["sharpe_vnindex_36"] = sharpe_tt
    b["dk1_thanh_khoan"] = b["gtgd_60"].fillna(0) >= nguong_gt
    b["dk2_fscore"] = (b["fscore_ty_le"] >= p["fscore_mua_ty_le"] - 1e-9).astype(object)
    b["dk3_buffett"] = (b["dat_buffett"] == True).astype(object)  # noqa: E712  (thiếu dữ liệu = không đạt)
    b.loc[tc, ["dk2_fscore", "dk3_buffett"]] = np.nan
    b["dk4_beta_sharpe"] = (b["beta_36"] <= p["beta_toi_da"]) & (b["sharpe_36"] >= sharpe_tt)
    b["dk5_ky_thuat"] = (b["gia_tren_ma50"] == 1) & (b["rsi14"] < p["rsi_tran"])
    b["dk6_cong_tac_m"] = bool(m_bat)
    return b


def ra_quyet_dinh(b: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Áp luật Mua/Giữ/Tránh và ghi lý do cho từng mã."""
    b = b.copy()
    ap_dung = b[TUY_CHON].notna().sum(axis=1)
    dat = b[TUY_CHON].apply(lambda c: c == True).sum(axis=1)  # noqa: E712
    can = ap_dung.apply(lambda k: math.ceil(p["so_dk_toi_thieu_mua"] * k / len(TUY_CHON) - 1e-9))
    tranh = (~b["dk1_thanh_khoan"]) | (b["fscore_ty_le"] <= p["fscore_tranh_ty_le"] + 1e-9)
    mua = b["dk1_thanh_khoan"] & b["dk6_cong_tac_m"].astype(bool) & (dat >= can)
    b["so_dk_tuy_chon_dat"], b["so_dk_tuy_chon_ap_dung"], b["so_dk_can_de_mua"] = dat, ap_dung, can
    b["khuyen_nghi"] = np.where(tranh, "Tránh", np.where(mua, "Mua", "Giữ"))
    ly_do = []
    for r in b.itertuples():
        if not r.dk1_thanh_khoan:
            ly_do.append("Không đạt thanh khoản (bắt buộc)")
        elif pd.notna(r.fscore_ty_le) and r.fscore_ty_le <= p["fscore_tranh_ty_le"] + 1e-9:
            ly_do.append(f"F-Score yếu ({r.fscore_ty_le * 9:.1f}/9 quy đổi ≤ 2/9)")
        elif r.khuyen_nghi == "Mua":
            ly_do.append(f"Đạt (1), (6) và {r.so_dk_tuy_chon_dat}/{r.so_dk_tuy_chon_ap_dung} điều kiện (2)–(5), cần {r.so_dk_can_de_mua}")
        else:
            thieu = "công tắc M tắt; " if not r.dk6_cong_tac_m else ""
            ly_do.append(f"{thieu}đạt {r.so_dk_tuy_chon_dat}/{r.so_dk_tuy_chon_ap_dung} điều kiện (2)–(5), cần {r.so_dk_can_de_mua}")
    b["ly_do"] = ly_do
    b["canh_bao"] = CANH_BAO
    return b


def chuan_hoa_dieu_kien(b: pd.DataFrame) -> pd.DataFrame:
    """Đưa cột điều kiện đọc từ CSV ("True"/"False"/trống) về True/False/NaN như lúc robot tính."""
    b = b.copy()
    for c in ["dk1_thanh_khoan", "dk6_cong_tac_m"] + list(TUY_CHON):
        b[c] = b[c].map(lambda v: v if pd.isna(v) or isinstance(v, bool) else str(v).strip() == "True")
    for c in ["dk1_thanh_khoan", "dk6_cong_tac_m"]:
        b[c] = b[c].fillna(False).astype(bool)
    return b


def xem_thu_m_bat(kn_bang: pd.DataFrame, p: dict) -> pd.DataFrame:
    """GIẢ ĐỊNH công tắc M bật: giữ nguyên 5 điều kiện còn lại, chỉ đặt (6) = True rồi áp CÙNG luật ra_quyet_dinh.
    Không thay khuyến nghị thật; dùng để trả lời câu hỏi 'nếu thị trường thuận thì robot sẽ mua mã nào'."""
    b = chuan_hoa_dieu_kien(kn_bang)
    b["dk6_cong_tac_m"] = True
    return ra_quyet_dinh(b, p)


def khuyen_nghi_thang(bang_thang: pd.DataFrame, chi_so: pd.DataFrame, r_tt: pd.Series, thang: pd.Period, ch: dict,
                      nguong_gt: float) -> tuple[pd.DataFrame, dict]:
    """Trọn quy trình robot cho một tháng: công tắc M → Sharpe VN-Index → 6 điều kiện → quyết định."""
    p = ch["khuyen_nghi"]
    m = cong_tac_m(chi_so, thang, p["ma_thang_cong_tac"])
    sh = sharpe_vnindex(r_tt, thang, ch["co_ban"]["cua_so_cuon_thang"], ch["rf"]["nam"] / 12)
    b = ra_quyet_dinh(bang_dieu_kien(bang_thang, m["bat"], sh, p, nguong_gt), p)
    return b, {**m, "sharpe_vnindex_36": sh, "thang": str(thang)}
