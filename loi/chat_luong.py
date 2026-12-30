"""Kiểm tra chất lượng dữ liệu (chạy TRƯỚC mọi tính toán). Lỗi nặng -> loại (chặn), KHÔNG tự điền bù.

Mỗi hàm kiểm trả một dict: nhom, kiem_tra, so_kiem, so_loi, muc_do, ma_lien_quan, quyet_dinh, anh_huong
và (nếu có) tập đối tượng bị chặn.
"""
import numpy as np
import pandas as pd


def _dong(nhom, kiem_tra, so_kiem, loi_ma, muc_do_neu_loi, quyet_dinh, anh_huong, chi_tiet=""):
    """Tạo một dòng nhật ký chất lượng."""
    ds = sorted(set(map(str, loi_ma)))
    return {"nhom": nhom, "kiem_tra": kiem_tra, "so_kiem": int(so_kiem), "so_loi": int(len(loi_ma)),
            "so_ma": len(ds), "muc_do": muc_do_neu_loi if len(loi_ma) else "ĐẠT",
            "ma_lien_quan": ", ".join(ds[:40]) + (" ..." if len(ds) > 40 else ""),
            "chi_tiet": chi_tiet, "quyet_dinh": quyet_dinh if len(loi_ma) else "Không cần xử lý",
            "anh_huong": anh_huong if len(loi_ma) else ""}


def kt_dong_lap(df: pd.DataFrame, khoa: list[str], nhom: str):
    """Dòng lặp theo khoá; mã có dòng lặp bị chặn."""
    lap = df[df.duplicated(khoa, keep=False)]
    return _dong(nhom, f"Dòng lặp theo khoá ({', '.join(khoa)})", len(df), lap["ma"].tolist(), "NẶNG",
                 "Chặn mã có dòng lặp (không tự chọn dòng)", "Mã bị loại khỏi phân tích"), set(lap["ma"])


def kt_o_trong(df: pd.DataFrame, cot: list[str], nhom: str):
    """Ô trống ở các cột bắt buộc."""
    trong = df[df[cot].isna().any(axis=1)]
    return _dong(nhom, f"Ô trống ở {', '.join(cot)}", len(df), trong["ma"].tolist(), "CẢNH BÁO",
                 "Giữ nguyên NaN, không điền bù; phép tính bỏ qua ô trống", "Giảm số quan sát")


def kt_gia_khong_hop_le(gia: pd.DataFrame):
    """Giá <= 0 hoặc khối lượng âm -> chặn mã."""
    sai = gia[(gia[["open", "high", "low", "close"]] <= 0).any(axis=1) | (gia["volume"] < 0)]
    return _dong("Giá", "Giá <= 0 hoặc khối lượng âm", len(gia), sai["ma"].tolist(), "NẶNG",
                 "Chặn mã", "Mã bị loại khỏi phân tích"), set(sai["ma"])


def thang_lo_loi(gia: pd.DataFrame, ls: pd.DataFrame, nguong_thang: float, nhay_gia: pd.DataFrame) -> dict[str, pd.Period]:
    """Tháng ĐẦU TIÊN mỗi mã lộ lỗi nặng về giá: dòng lặp, giá <= 0 hoặc khối lượng âm, lợi suất tháng vượt ngưỡng kèm phiên nhảy giá.
    Kiểm thử tại tháng t chỉ được chặn mã đã lộ lỗi tới hết t−1 (xem chan_toi), nên không nhìn trước."""
    sai = gia[(gia[["open", "high", "low", "close"]] <= 0).any(axis=1) | (gia["volume"] < 0) | gia.duplicated(["ma", "ngay"], keep=False)]
    su_kien = [(m, _thang(t)) for m, t in zip(sai["ma"], sai["ngay"])]
    s = ls.stack().dropna()
    co_nhay = {(m, _thang(t)) for m, t in zip(nhay_gia["ma"], nhay_gia["ngay"])}
    su_kien += [(m, _thang(t)) for t, m in s[s.abs() > nguong_thang].index if (m, _thang(t)) in co_nhay]
    dau: dict[str, pd.Period] = {}
    for m, t in su_kien:
        dau[m] = min(t, dau.get(m, t))
    return dau


def chan_toi(chan, t: pd.Period) -> set:
    """Tập mã bị chặn khi đứng ở đầu tháng t. chan: {mã: tháng lộ lỗi} (theo thời điểm) hoặc một tập cố định."""
    return {m for m, x in chan.items() if x <= t - 1} if isinstance(chan, dict) else set(chan)


def kt_nhay_gia(gia: pd.DataFrame, nguong: float):
    """Giá đóng cửa ngày thay đổi vượt ±nguong (nghi chưa điều chỉnh chia tách/thưởng)."""
    g = gia.sort_values(["ma", "ngay"])
    bien = g.groupby("ma")["close"].pct_change()
    loi = g[bien.abs() > nguong].assign(bien=bien[bien.abs() > nguong])
    chi_tiet = "; ".join(f"{r.ma} {r.ngay:%Y-%m-%d} {r.bien:+.0%}" for r in loi.head(15).itertuples())
    return _dong("Giá", f"Giá ngày thay đổi > ±{nguong:.0%}", len(g), loi["ma"].tolist(), "CẢNH BÁO",
                 "Liệt kê để rà soát; giữ dữ liệu (nguồn đã điều chỉnh, có thể là phiên đầu sau tạm ngừng)",
                 "Có thể làm lệch lợi suất tháng của các mã này", chi_tiet), loi[["ma", "ngay", "bien"]]


def _thang(x) -> pd.Period:
    """Quy mọi kiểu nhãn thời gian về kỳ tháng để so khớp."""
    return x if isinstance(x, pd.Period) else pd.Timestamp(x).to_period("M")


def kt_ls_thang(ls: pd.DataFrame, nguong: float, nhay_gia: pd.DataFrame | None = None):
    """Lợi suất tháng vượt ±nguong.
    Tháng đó CÓ phiên nhảy giá vượt ngưỡng ngày (dấu hiệu chia tách/thưởng chưa điều chỉnh) -> NẶNG, chặn mã.
    Không có phiên nào vượt ngưỡng ngày (tăng/giảm dồn trong biên độ trần/sàn) -> biến động thật, CẢNH BÁO, giữ.
    Trả (danh sách dòng nhật ký, tập mã bị chặn)."""
    s = ls.stack().dropna()   # dropna: pandas 3 không còn tự bỏ ô trống khi stack
    loi = s[s.abs() > nguong]
    co_nhay = set()
    if nhay_gia is not None and len(nhay_gia):
        co_nhay = {(m, _thang(t)) for m, t in zip(nhay_gia["ma"], nhay_gia["ngay"])}
    nang = loi[[(m, _thang(t)) in co_nhay for t, m in loi.index]]
    nhe = loi.drop(nang.index)
    ct = lambda x: "; ".join(f"{m} {t} {v:+.0%}" for (t, m), v in x.head(15).items())
    d1 = _dong("Lợi suất", f"Lợi suất tháng > ±{nguong:.0%} VÀ có phiên nhảy giá vượt ngưỡng ngày", s.size,
               [m for _, m in nang.index], "NẶNG", "Chặn mã khỏi nhóm cổ phiếu đủ điều kiện phân tích (nghi chưa điều chỉnh chia tách/thưởng; không tự sửa giá)",
               "Giảm số mã phân tích", ct(nang))
    d2 = _dong("Lợi suất", f"Lợi suất tháng > ±{nguong:.0%}, mọi phiên trong biên độ", s.size,
               [m for _, m in nhe.index], "CẢNH BÁO", "Giữ: tăng/giảm dồn qua nhiều phiên trong biên độ trần/sàn là biến động thật",
               "Mã biến động rất mạnh; làm tăng độ lệch chuẩn danh mục", ct(nhe))
    return [d1, d2], {m for _, m in nang.index}


def kt_thang_0(ls: pd.DataFrame, nguong: float):
    """Tỷ lệ tháng lợi suất đúng bằng 0 theo mã; > nguong -> cờ thanh khoản kém."""
    co = ls.notna().sum()
    ty_le = (ls == 0).sum() / co.where(co > 0)
    loi = ty_le[ty_le > nguong]
    return _dong("Lợi suất", f"Tỷ lệ tháng lợi suất = 0 > {nguong:.0%}", len(ty_le), loi.index.tolist(), "CẢNH BÁO",
                 "Gắn cờ thanh khoản kém; bộ lọc thanh khoản quyết định có dùng hay không",
                 "Beta/độ lệch chuẩn của mã này bị thấp giả tạo"), ty_le


def kt_chi_tieu_thieu(ct: pd.DataFrame, cot: list[str]):
    """Chỉ tiêu BCTC thiếu/đổi tên giữa các năm: tỷ lệ có giá trị theo năm cho từng chỉ tiêu then chốt."""
    phu = ct.groupby("nam")[cot].apply(lambda x: x.notna().mean())
    thieu = [(c, int(n)) for n in phu.index for c in cot if phu.loc[n, c] < 0.5]
    chi_tiet = "; ".join(f"{c}-{n}" for c, n in thieu[:20])
    return _dong("BCTC", "Chỉ tiêu then chốt thiếu (< 50% mã có) theo năm", phu.size, [c for c, _ in thieu], "CẢNH BÁO",
                 "Tín hiệu dùng chỉ tiêu thiếu bị loại năm đó (quy đổi ngưỡng theo số tín hiệu chấm được)",
                 "Giảm số tín hiệu F-Score chấm được", chi_tiet), phu


def kt_dong_tien(ct: pd.DataFrame, sai_so: float):
    """Dấu dòng tiền kinh doanh: kiểm bằng cân đối tiền.

    Tiền cuối kỳ − đầu kỳ − ảnh hưởng tỷ giá phải = CFO + CFI + CFF. Nếu không khớp mà đổi dấu CFO thì khớp
    -> CFO bị đảo dấu khi số hoá -> loại (mã, năm) khỏi F-Score (không tự sửa dấu)."""
    d = ct.dropna(subset=["cfo", "cfi", "cff", "tien_dau_ky", "tien_cuoi_ky"]).copy()
    bien = d["tien_cuoi_ky"] - d["tien_dau_ky"] - d["anh_huong_ty_gia"].fillna(0)
    thang = d["cfo"] + d["cfi"] + d["cff"]
    mau = np.maximum(d[["cfo", "cfi", "cff"]].abs().sum(axis=1), 1.0)
    khop = (bien - thang).abs() / mau <= sai_so
    khop_dao = (bien - (-d["cfo"] + d["cfi"] + d["cff"])).abs() / mau <= sai_so
    dao = d[~khop & khop_dao & (d["cfo"].abs() > 0)]
    lech = d[~khop & ~khop_dao]
    ty_le_am = float((ct["cfo"] < 0).mean())
    r1 = _dong("BCTC", "CFO bị đảo dấu (đổi dấu CFO thì cân đối tiền mới khớp)", len(d),
               (dao["ma"] + "-" + dao["nam"].astype(str)).tolist(), "NẶNG",
               "Loại (mã, năm) khỏi F-Score; không tự sửa dấu", "Giảm quan sát F-Score",
               f"Tỷ lệ CFO âm toàn mẫu: {ty_le_am:.1%}")
    r2 = _dong("BCTC", f"Cân đối tiền lệch > {sai_so:.0%} (không giải thích bằng đổi dấu)", len(d),
               (lech["ma"] + "-" + lech["nam"].astype(str)).tolist(), "CẢNH BÁO",
               "Giữ, ghi nhận để rà soát", "Có thể sai số liệu dòng tiền các năm này")
    return [r1, r2], set(zip(dao["ma"], dao["nam"]))


def kt_can_doi(ct: pd.DataFrame, sai_so: float):
    """Tổng tài sản = Nợ phải trả + Vốn chủ (+ lợi ích cổ đông thiểu số trình bày ngoài vốn chủ trước 2015)."""
    d = ct.dropna(subset=["tts", "npt", "vcsh"])
    lech = (d["tts"] - d["npt"] - d["vcsh"] - d["nci_ngoai_vcsh"].fillna(0)).abs() / d["tts"].where(d["tts"] > 0)
    sai = d[lech > sai_so]
    return _dong("BCTC", f"Cân đối kế toán lệch > {sai_so:.0%}", len(d), (sai["ma"] + "-" + sai["nam"].astype(str)).tolist(),
                 "NẶNG", "Loại (mã, năm) khỏi F-Score/Buffett", "Giảm quan sát"), set(zip(sai["ma"], sai["nam"]))


def kt_du_nam(ct: pd.DataFrame, so_nam: int, nam_tu: int):
    """Mã có đủ `so_nam` năm báo cáo (có tổng tài sản) từ năm `nam_tu`."""
    dem = ct[(ct["nam"] >= nam_tu) & ct["tts"].notna()].groupby("ma")["nam"].nunique()
    thieu = dem[dem < so_nam]
    return _dong("BCTC", f"Mã có < {so_nam} năm BCTC (từ {nam_tu})", len(dem), thieu.index.tolist(), "CẢNH BÁO",
                 "Không đưa vào bộ lọc cần chuỗi 5 năm (Buffett)", "Giảm số mã ở tầng BCTC",
                 f"Đủ {so_nam} năm: {int((dem >= so_nam).sum())}/{len(dem)} mã"), set(dem[dem >= so_nam].index)


def kt_bien_gop_trung(cs: pd.DataFrame, so_ma_toi_thieu: int = 5):
    """Biên lợi nhuận gộp trùng MỘT giá trị cho mọi mã trong một năm (dấu hiệu lỗi cột)."""
    loi = []
    for nam, g in cs.dropna(subset=["bien_gop"]).groupby("nam"):
        if len(g) >= so_ma_toi_thieu and g["bien_gop"].round(8).nunique() == 1:
            loi.append(int(nam))
    return _dong("BCTC", "Biên lợi nhuận gộp trùng một giá trị cho mọi mã trong năm", cs["nam"].nunique(),
                 [str(n) for n in loi], "NẶNG", "Bỏ tín hiệu biên gộp các năm này", "Giảm tín hiệu F-Score"), set(loi)
