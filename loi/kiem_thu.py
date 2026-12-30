"""Kiểm thử walk-forward: dữ liệu quá khứ (học) → dữ liệu mới.

Mỗi tháng tái cân bằng t (tháng 5 hằng năm): sàng lọc bằng bảng đặc trưng THEO THỜI ĐIỂM của tháng t (giá tới cuối t−1, BCTC năm
được phép dùng ở t, danh sách chặn chỉ gồm mã đã lộ lỗi tới cuối t−1) → chọn N mã → ước lượng trên tối đa 60 tháng tới t−1 → tối ưu
→ giữ tới lần chọn sau. Phí tính trên phần danh mục thay đổi, kể cả khi mua bán vì công tắc M. Tiền chưa đầu tư hưởng Rf (GIẢ ĐỊNH).
Mã ngừng giao dịch hẳn khi đang nắm giữ bị ghi lỗ (du_lieu.loi_suat_nam_giu; mức lỗ là giả định, lý do phải tính: Shumway, 1997), phần còn lại chuyển thành tiền.
Công tắc M (che_do_m): "chan_mua_moi" = M tắt thì không mua thêm, vẫn giữ mã còn đạt; "thoat_het" = M tắt thì bán hết; "khong" = bỏ qua.
Suy giảm ngoài mẫu = Sharpe kỳ vọng lúc tối ưu − Sharpe thực hiện 12 tháng sau (Michaud, 1989; DeMiguel et al., 2009).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from loi import danh_muc as dm
from loi import loc
from loi.chat_luong import chan_toi


def chon_tai_thang(bang_thang: pd.DataFrame, ch: dict, cfg: dict, ma_bi_chan: set, chi_dieu_kien: bool) -> list[str]:
    """Danh sách mã tại tháng tái cân bằng: hoặc toàn bộ nhóm đủ điều kiện, hoặc N mã đứng đầu sau bộ lọc."""
    kq = loc.chay_bo_loc(bang_thang, ch, cfg, ma_bi_chan)
    if chi_dieu_kien:
        return kq["bang"].loc[kq["bang"]["du_dieu_kien"], "ma"].tolist()
    return kq["top"]["ma"].tolist()


def ty_trong_tai_thang(ds: list[str], ls: pd.DataFrame, r_tt: pd.Series, t: pd.Period, rf: float, pdm: dict,
                       phuong_an: str) -> tuple[pd.Series, float, str]:
    """Tỷ trọng cho các mã đã chọn, ước lượng chỉ bằng dữ liệu tới t−1. Trả (tỷ trọng, Sharpe kỳ vọng, ghi chú)."""
    if not ds:
        return pd.Series(dtype=float), np.nan, "không mã nào đạt: giữ tiền mặt"
    n = len(ds)
    deu = dm.chia_deu_trong_tran(ds, pdm["tran"])
    qua_khu = ls.loc[:t - 1, ds]
    canh_bao = dm.kiem_rang_buoc(n, pdm["san"], pdm["tran"])
    if phuong_an == "Chia đều" or canh_bao:
        # chia đều không cần tối ưu: chỉ ước lượng μ, Σ để có Sharpe kỳ vọng
        ghi_chu = ""
        if deu.sum() < 1 - 1e-9:
            ghi_chu = f"chỉ {n} mã đạt: mỗi mã tối đa {pdm['tran']:.0%}, còn lại giữ tiền"
        elif canh_bao and phuong_an != "Chia đều":
            ghi_chu = "ràng buộc không khả thi: chia đều"
        if n < 2:
            return deu, np.nan, ghi_chu
        x = dm.cua_so_uoc_luong(qua_khu.tail(pdm["cua_so_thang"]), pdm["so_thang_uoc_luong_toi_thieu"])
        mu, _ = dm.uoc_luong_mu(x, r_tt.loc[:t - 1], rf, pdm["che_do_mu"], pdm["lambda_thu_hep"])
        cov = dm.uoc_luong_sigma(x, pdm["che_do_sigma"])
        return deu, float(dm.hieu_suat((deu / deu.sum()).values, mu, cov, rf)["sharpe"]), ghi_chu
    try:
        kq = dm.xay_danh_muc(qua_khu, r_tt.loc[:t - 1], rf, pdm)
    except (ValueError, np.linalg.LinAlgError):
        return deu, np.nan, "không ước lượng được: chia đều"
    return kq["ty_trong"][phuong_an], float(kq["hieu_suat"].loc[phuong_an, "sharpe"]), ""


def _giao_dich(w: pd.Series, dich: pd.Series, bat: bool, che_do: str, chon_lai: bool, cho_mua: bool) -> tuple[pd.Series, bool, str]:
    """Tỷ trọng sau giao dịch đầu tháng. dich = tỷ trọng đã chọn ở lần tái cân bằng gần nhất. Trả (tỷ trọng, còn chờ mua, lý do)."""
    if che_do == "thoat_het":
        if not bat:
            return dich.iloc[:0], True, "M tắt: bán hết" if len(w) else ""
        return (dich, False, "chọn lại mã" if chon_lai else "M bật lại: mua") if (chon_lai or cho_mua) else (w, False, "")
    if che_do == "chan_mua_moi" and not bat:
        if not chon_lai:
            return w, cho_mua, ""
        giu = pd.concat([w, dich], axis=1, keys=["w", "d"]).fillna(0.0).min(axis=1)   # chỉ bán, không mua thêm
        return giu[giu > 1e-9], True, "chọn lại mã, M tắt: chỉ bán, chưa mua"
    if chon_lai or cho_mua:
        return dich, False, "chọn lại mã" if chon_lai else "M bật lại: mua đủ"
    return w, False, ""


def mo_phong(dac_trung: dict, ls: pd.DataFrame, r_tt: pd.Series, ch: dict, cfg: dict, pdm: dict, phuong_an: str,
             phi: float, ma_bi_chan, thang_dau: pd.Period, thang_cuoi: pd.Period | None = None,
             chi_dieu_kien: bool = False, ls_giu: pd.DataFrame | None = None, m_bat: pd.Series | None = None,
             che_do_m: str = "khong") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mô phỏng walk-forward. dac_trung: {tháng: bảng đặc trưng tháng đó}; ma_bi_chan: {mã: tháng lộ lỗi} hoặc tập cố định;
    ls: lợi suất tháng để ước lượng; ls_giu: lợi suất khi đang nắm giữ (gồm lỗ do ngừng giao dịch), bỏ trống thì dùng ls và ô thiếu = 0;
    m_bat: trạng thái công tắc M đầu mỗi tháng. Trả (bảng tháng, nhật ký chọn mã)."""
    kt = ch["kiem_thu"]
    rf = ch["rf"]["nam"]
    thang_cuoi = thang_cuoi or ls.index.max()
    nam_giu = ls.fillna(0.0) if ls_giu is None else ls_giu
    che_do = che_do_m if m_bat is not None else "khong"
    w, dich, cho_mua = pd.Series(dtype=float), pd.Series(dtype=float), False
    rows, nhat_ky = [], []
    for t in pd.period_range(thang_dau, thang_cuoi, freq="M"):
        bat = bool(m_bat.get(t, True)) if m_bat is not None else True
        chon_lai = (t == thang_dau or t.month == kt["thang_tai_can_bang"]) and t in dac_trung
        if chon_lai:
            ds = [m for m in chon_tai_thang(dac_trung[t], ch, cfg, chan_toi(ma_bi_chan, t), chi_dieu_kien) if m in ls.columns]
            dich, sh_kv, ghi_chu = ty_trong_tai_thang(ds, ls, r_tt, t, rf, pdm, phuong_an)
            nhat_ky.append({"thang": str(t), "so_ma": len(dich), "ma": ", ".join(dich.index[:40]), "sharpe_ky_vong": sh_kv,
                            "ty_trong": ", ".join(f"{m} {v:.1%}" for m, v in dich.sort_values(ascending=False).head(40).items()),
                            "ghi_chu": ghi_chu, "cong_tac_m": "BẬT" if bat else "TẮT"})
        moi, cho_mua, ly_do = _giao_dich(w, dich, bat, che_do, chon_lai, cho_mua)
        hop = moi.index.union(w.index)
        vq = float((moi.reindex(hop, fill_value=0) - w.reindex(hop, fill_value=0)).abs().sum()) if ly_do else 0.0
        w = moi
        r = nam_giu.loc[t].reindex(w.index).astype(float) if (len(w) and t in nam_giu.index) else pd.Series(dtype=float)
        w, r = w[r.notna()] if len(w) else w, r.dropna()      # mã đã ghi lỗ ở tháng trước: phần còn lại là tiền
        tien = max(0.0, 1.0 - float(w.sum()))
        ls_gop = float((w * r).sum()) + tien * rf / 12
        chi_phi = phi * vq
        rows.append({"thang": t, "ls_gop": ls_gop, "chi_phi": chi_phi, "ls_rong": (1 - chi_phi) * (1 + ls_gop) - 1,
                     "vong_quay": vq, "so_ma": len(w), "ty_trong_tien": tien, "cong_tac_m": bat, "giao_dich": ly_do})
        if len(w):  # tỷ trọng trôi theo lợi suất, mẫu số gồm cả tiền
            w = w * (1 + r) / (1 + ls_gop)
    return pd.DataFrame(rows).set_index("thang"), pd.DataFrame(nhat_ky)


def kiem_dinh_vuot_troi(r: pd.Series, r_tt: pd.Series, tre: int = 3) -> dict:
    """Kiểm định t (Newey-West) cho trung bình lợi suất vượt trội tháng r − r_VNIndex."""
    d = (r - r_tt.reindex(r.index)).dropna()
    if len(d) < 12:
        return {}
    m = sm.OLS(d.values, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": tre})
    return {"vuot_troi_tb_thang": float(m.params[0]), "t_nw_vuot_troi": float(m.tvalues[0]), "p_nw_vuot_troi": float(m.pvalues[0])}


def chi_so_hieu_qua(r: pd.Series, rf_thang: float, r_tt: pd.Series | None = None, vong_quay: pd.Series | None = None) -> dict:
    """CAGR, σ năm, Sharpe, sụt giảm lớn nhất, vòng quay/năm, alpha năm (CAPM, Newey-West), kiểm định t vượt trội."""
    r = r.dropna()
    if len(r) == 0:
        return {}
    g = (1 + r).cumprod()
    nam = len(r) / 12
    sd = r.std(ddof=1)
    kq = {"so_thang": len(r), "cagr": float(g.iloc[-1] ** (1 / nam) - 1), "do_lech_nam": float(sd * np.sqrt(12)),
          "sharpe": float((r.mean() - rf_thang) / sd * np.sqrt(12)) if sd > 0 else np.nan,
          "sut_giam_lon_nhat": float((g / g.cummax() - 1).min()), "tong_loi_suat": float(g.iloc[-1] - 1)}
    if vong_quay is not None:
        kq["vong_quay_nam"] = float(vong_quay.reindex(r.index).sum() / nam)
    if r_tt is not None:
        d = pd.concat([r - rf_thang, r_tt - rf_thang], axis=1, keys=["y", "x"]).dropna()
        if len(d) >= 12 and d["y"].std() > 0:
            m = sm.OLS(d["y"], sm.add_constant(d["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
            kq.update({"alpha_nam": float(m.params["const"] * 12), "p_alpha": float(m.pvalues["const"]), "beta": float(m.params["x"])})
        kq.update(kiem_dinh_vuot_troi(r, r_tt))
    return kq


def theo_pha(cac_chuoi: dict, moc_cat: pd.Period, rf_thang: float, r_tt: pd.Series, vong_quay: dict) -> pd.DataFrame:
    """Bảng chỉ số hiệu quả cho từng chiến lược × pha (học ≤ mốc cắt, dữ liệu mới > mốc cắt, toàn kỳ)."""
    rows = []
    for ten, r in cac_chuoi.items():
        for pha, x in [("Học (≤ mốc cắt)", r[r.index <= moc_cat]), ("Dữ liệu mới (> mốc cắt)", r[r.index > moc_cat]), ("Toàn kỳ", r)]:
            rows.append({"pha": pha, "chien_luoc": ten,
                         **chi_so_hieu_qua(x, rf_thang, r_tt if ten != "VN-Index" else None, vong_quay.get(ten))})
    return pd.DataFrame(rows)


def suy_giam_ngoai_mau(nhat_ky: pd.DataFrame, r: pd.Series, rf_thang: float, moc_cat: pd.Period) -> pd.DataFrame:
    """Mỗi lần tái cân bằng: Sharpe kỳ vọng lúc tối ưu, Sharpe thực hiện 12 tháng giữ, chênh lệch (suy giảm)."""
    rows = []
    for x in nhat_ky.itertuples():
        t = pd.Period(x.thang, "M")
        giu = r[(r.index >= t) & (r.index <= t + 11)]
        sh = float((giu.mean() - rf_thang) / giu.std(ddof=1) * np.sqrt(12)) if len(giu) >= 6 and giu.std() > 0 else np.nan
        rows.append({"thang": x.thang, "pha": "Học" if t <= moc_cat else "Dữ liệu mới", "sharpe_ky_vong": x.sharpe_ky_vong,
                     "sharpe_thuc_hien": sh, "suy_giam": x.sharpe_ky_vong - sh if pd.notna(x.sharpe_ky_vong) else np.nan})
    return pd.DataFrame(rows)


def loi_suat_theo_nam(cac_chuoi: dict) -> pd.DataFrame:
    """Lợi suất kép theo từng năm dương lịch."""
    return pd.DataFrame({ten: r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1) for ten, r in cac_chuoi.items()})


def bang_ablation(bang_pha: pd.DataFrame, thu_tu: list[str], pha: str = "Toàn kỳ") -> pd.DataFrame:
    """Tách đóng góp: CAGR và Sharpe từng tầng, phần tăng thêm so với tầng trước (cộng dồn khớp tổng chênh lệch)."""
    b = bang_pha[(bang_pha["pha"] == pha) & bang_pha["chien_luoc"].isin(thu_tu)].set_index("chien_luoc").reindex(thu_tu)
    kq = b[["cagr", "sharpe"]].copy()
    kq["cagr_tang_them"] = kq["cagr"].diff()
    kq["sharpe_tang_them"] = kq["sharpe"].diff()
    return kq.reset_index()


def dong_gop_theo_nam(r: pd.Series, r_tt: pd.Series) -> pd.DataFrame:
    """Mức chênh CAGR so với VN-Index phụ thuộc vào năm nào: chênh từng năm và chênh CAGR khi BỎ năm đó ra khỏi cả hai chuỗi."""
    r_tt = r_tt.reindex(r.index)
    cagr = lambda x: float((1 + x).prod() ** (12 / len(x)) - 1)
    rows = []
    for nam in sorted(set(r.index.year)):
        trong, con = r.index.year == nam, r.index.year != nam
        a, b = float((1 + r[trong]).prod() - 1), float((1 + r_tt[trong]).prod() - 1)
        rows.append({"nam": nam, "danh_muc": a, "vnindex": b, "chenh": a - b, "chenh_cagr_neu_bo_nam": cagr(r[con]) - cagr(r_tt[con])})
    return pd.DataFrame(rows)
