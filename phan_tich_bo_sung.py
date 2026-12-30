"""Phân tích BỔ SUNG (chạy ngoài web, sau chay_pipeline.py): độ nhạy và các con số cần công bố thêm.

Cách chạy:  .venv\\Scripts\\python.exe phan_tich_bo_sung.py          (khoảng một phút, dùng 4 tiến trình)
Ghi:  ket_qua/do_nhay_nguong.csv        – đổi MỘT tham số mỗi lần, chạy cả khi có và khi không có công tắc M
      ket_qua/tac_dong_sua_loi.csv      – kết quả thay đổi thế nào sau từng lỗi đã sửa
      ket_qua/tac_dong_xu_ly_du_lieu.csv – kết quả thay đổi thế nào nếu xử lý dữ liệu theo cách khác
      ket_qua/kiem_thu_theo_giai_doan.csv, ket_qua/kiem_thu_dong_gop_nam.csv
      ket_qua/doi_chieu_bctc.csv          – BCTC đang dùng so với số công ty công bố (data/doi_chieu_cong_bo.csv)
      ket_qua/bo_sung_phan_bien.json    – kết quả gần đây, giả định cổ tức VN-Index, thanh khoản MVN, giá PNJ, số tháng cần để t = 2
Chỉ để CÔNG BỐ: tham số mặc định vẫn là cau_hinh.yaml, không đổi theo bảng này.
"""
import copy
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from loi import kiem_thu as kt
from loi import loc
from loi.du_lieu import (DATA, KET_QUA, doc_bctc, doc_cau_hinh, doc_co_tuc, doc_gia, doc_loi_suat_thang, gia_cuoi_thang, loi_suat_nam_giu,
                         ma_ngung_giao_dich)

CH_ = "Cấu hình hiện tại"
SO_TIEN_TRINH = 4
DV: dict = {}      # đầu vào dùng chung trong mỗi tiến trình


def tai_dau_vao() -> dict:
    """Đọc lại đầu vào kiểm thử từ ket_qua/ (cùng cách web làm ở trang 5)."""
    d = pd.read_parquet(KET_QUA / "dac_trung_thang.parquet")
    d["thang"] = pd.PeriodIndex(d["thang"], freq="M")
    d["la_tai_chinh"] = d["la_tai_chinh"].fillna(False).astype(bool)
    ls = doc_loi_suat_thang()
    with open(KET_QUA / "tom_tat.json", encoding="utf-8") as f:
        tt = json.load(f)
    m = pd.read_csv(KET_QUA / "cong_tac_m_lich_su.csv")
    return {"theo_thang": {t: g.reset_index(drop=True) for t, g in d.groupby("thang")}, "ls": ls, "r_tt": ls["VNINDEX"],
            "ls_giu": doc_loi_suat_thang("loi_suat_nam_giu.parquet"), "tt": tt, "bang_nay": d[d["thang"] == d["thang"].max()],
            "thang_chan": {k: pd.Period(v, "M") for k, v in tt["chat_luong"]["thang_bi_chan"].items()},
            "m_bat": pd.Series(m["bat"].astype(bool).values, index=pd.PeriodIndex(m["thang"], freq="M"))}


def khoi_dong() -> None:
    """Mỗi tiến trình đọc đầu vào một lần."""
    DV.update(tai_dau_vao())


def cfg_mac_dinh(ch: dict) -> dict:
    """Cấu hình lọc mặc định, số tháng tối thiểu theo kiểm thử (24) như pipeline."""
    c = loc.cau_hinh_mac_dinh(ch)
    c["dieu_kien"]["so_thang_toi_thieu"] = ch["kiem_thu"]["so_thang_toi_thieu"]
    return c


def mo_phong(ch: dict, cfg: dict, p: dict, che_do_m: str, chan=None, ls_giu="mac_dinh") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Một lần walk-forward. chan: danh sách chặn thay thế; ls_giu=None: ô thiếu tính lợi suất 0 như cách cũ."""
    return kt.mo_phong(DV["theo_thang"], DV["ls"], DV["r_tt"], ch, cfg, p, p["muc_tieu"], ch["kiem_thu"]["phi"],
                       DV["thang_chan"] if chan is None else chan, pd.Period(ch["kiem_thu"]["thang_bat_dau"], "M"), DV["ls"].index.max(),
                       ls_giu=DV["ls_giu"] if isinstance(ls_giu, str) else ls_giu, m_bat=DV["m_bat"], che_do_m=che_do_m)


def chi_so_pha(r: pd.Series, r_tt: pd.Series, ch: dict, duoi: str = "") -> dict:
    """CAGR, Sharpe, sụt giảm, t Newey-West của phần dữ liệu mới và của toàn kỳ."""
    moc, rf_t = pd.Period(ch["giai_doan"]["moc_cat"], "M"), ch["rf"]["nam"] / 12
    a, b = kt.chi_so_hieu_qua(r[r.index > moc], rf_t, r_tt), kt.chi_so_hieu_qua(r, rf_t, r_tt)
    kq = {"cagr_moi": a.get("cagr"), "t_moi": a.get("t_nw_vuot_troi"), "sharpe_moi": a.get("sharpe"), "sut_giam_moi": a.get("sut_giam_lon_nhat"),
          "cagr_toan_ky": b.get("cagr"), "sharpe_toan_ky": b.get("sharpe"), "sut_giam_toan_ky": b.get("sut_giam_lon_nhat")}
    return {k + duoi: v for k, v in kq.items()}


# ------------------------------------------------------------------ độ nhạy
# mỗi biến thể: (nhóm, nhãn, danh sách phép gán (nơi, khoá..., giá trị)); nơi: "ch", "cfg", "p"
def cac_bien_the() -> list[tuple]:
    """Danh sách phép đổi MỘT tham số."""
    cs = lambda k, v, o="gia_tri": ("cfg", "chi_so", k, o, v)
    ds = [("Mặc định", "Mặc định (cau_hinh.yaml)", [])]
    ds += [("Tháng chọn lại mã", f"Tháng {v}", [("ch", "kiem_thu", "thang_tai_can_bang", v)]) for v in [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12]]
    ds += [("Số mã N", f"N = {v}", [("cfg", "so_ma", v)]) for v in [5, 7, 15, 20]]
    ds += [("Thanh khoản (tỷ đồng/phiên)", f"{v:g} tỷ", [("cfg", "dieu_kien", "gtgd_toi_thieu", v * 1e9), cs("thanh_khoan", v)]) for v in [0.5, 2, 5, 10]]
    ds += [("F-Score", "Bỏ ngưỡng F-Score", [cs("fscore", False, "bat")]), ("F-Score", "F ≥ 5/9", [cs("fscore", 5)]),
           ("F-Score", "F ≥ 7/9", [cs("fscore", 7)]), ("F-Score", "Không cộng F-Score vào điểm xếp hạng", [cs("fscore", 0, "trong_so")])]
    ds += [("ROE bình quân 5 năm", f"≥ {v}%", [cs("roe_tb5", v)]) for v in [12, 17, 20]]
    ds += [("ROE năm thấp nhất", f"≥ {v}%", [cs("roe_min5", v)]) for v in [5, 12]]
    ds += [("Nợ / tổng tài sản", f"≤ {v}%", [cs("no_ts", v)]) for v in [40, 60]]
    ds += [("Phân vị σROA", f"≤ {v}", [cs("sigma_roa", v)]) for v in [33, 67]]
    ds += [("Hệ số thu hẹp λ", f"λ = {v:g}", [("p", "lambda_thu_hep", v)]) for v in [0, 0.25, 0.75, 1]]
    ds += [("Trần tỷ trọng", f"Trần {int(v * 100)}%", [("p", "tran", v)]) for v in [0.2, 0.3]]
    return ds


def chay_bien_the(bt: tuple) -> dict:
    """Một dòng của bảng độ nhạy: kết quả khi có công tắc M (cấu hình đầy đủ) và khi không có."""
    nhom, nhan, sua = bt
    goc = doc_cau_hinh()
    noi = {"ch": goc, "cfg": cfg_mac_dinh(goc), "p": copy.deepcopy(goc["danh_muc"])}
    for ten, *khoa, gia_tri in sua:
        o = noi[ten]
        for k in khoa[:-1]:
            o = o[k]
        o[khoa[-1]] = gia_tri
    dong = {"nhom": nhom, "bien_the": nhan}
    for che_do, duoi in [(goc["kiem_thu"]["che_do_m"], ""), ("khong", "_khong_m")]:
        kq, nk = mo_phong(noi["ch"], noi["cfg"], noi["p"], che_do)
        dong |= chi_so_pha(kq["ls_rong"], DV["r_tt"], goc, duoi)
    return dong | {"so_ky_khong_co_ma": int((nk["so_ma"] == 0).sum()), "so_ma_tb": float(nk["so_ma"].mean())}


# ------------------------------------------------------------------ tác động của việc sửa lỗi và xử lý dữ liệu
def bang_sua_loi(ch: dict) -> pd.DataFrame:
    """Cộng dồn từng sửa đổi lên cách tính cũ (chuỗi cũ lưu ở ket_qua/ket_qua_truoc_sua.csv)."""
    cu = pd.read_csv(KET_QUA / "ket_qua_truoc_sua.csv")
    r = {"Cách tính trước khi sửa": pd.Series(cu[CH_].values, index=pd.PeriodIndex(cu["thang"], freq="M"))}
    cfg, p = cfg_mac_dinh(ch), ch["danh_muc"]
    toan_bo = set(DV["thang_chan"])
    r["+ Giữ trần 40% khi chỉ có 2 mã, tiền hưởng Rf"] = mo_phong(ch, cfg, p, "khong", chan=toan_bo, ls_giu=None)[0]["ls_rong"]
    r["+ Danh sách chặn theo thời điểm"] = mo_phong(ch, cfg, p, "khong", ls_giu=None)[0]["ls_rong"]
    r["+ Tính tháng tạm ngừng và lỗ khi ngừng giao dịch"] = mo_phong(ch, cfg, p, "khong")[0]["ls_rong"]
    r["+ Công tắc M trong kiểm thử chính, có phí"] = mo_phong(ch, cfg, p, ch["kiem_thu"]["che_do_m"])[0]["ls_rong"]
    return pd.DataFrame([{"buoc": k, **chi_so_pha(v, DV["r_tt"], ch)} for k, v in r.items()])


def bang_xu_ly_du_lieu(ch: dict) -> tuple[pd.DataFrame, dict]:
    """Kết quả nếu xử lý dữ liệu theo cách khác: không chặn mã lỗi, chặn cả danh sách, mức lỗ khi ngừng giao dịch."""
    cfg, p, m = cfg_mac_dinh(ch), ch["danh_muc"], ch["kiem_thu"]["che_do_m"]
    gia = doc_gia(cot=["ma", "ngay", "close", "volume"])
    gct = gia_cuoi_thang(gia[gia["ma"].isin(DV["ls"].columns)], gia["ngay"].max())
    ngung = ma_ngung_giao_dich(gia, gct)
    ds = [("Cách đang dùng", {})]
    ds += [("Không chặn mã nào", {"chan": set()}), ("Chặn cả danh sách lộ lỗi 2016–2026 (cách cũ, nhìn trước)", {"chan": set(DV["thang_chan"])})]
    ds += [(f"Mã ngừng giao dịch lỗ {v:.0%}", {"ls_giu": loi_suat_nam_giu(gct, ngung, v)}) for v in ch["kiem_thu"]["ty_le_mat_do_nhay"]]
    rows, giu = [], []
    for ten, tham in ds:
        kq, _ = mo_phong(ch, cfg, p, m, **tham)
        rows.append({"cach_xu_ly": ten, **chi_so_pha(kq["ls_rong"], DV["r_tt"], ch)})
    # mã đang nắm giữ thì ngừng giao dịch hoặc lộ lỗi (theo danh mục được chọn mỗi tháng 5)
    _, nk = mo_phong(ch, cfg, p, m)
    for x in nk.itertuples():
        t = pd.Period(x.thang, "M")
        for ma in x.ma.split(", "):
            if ma in ngung.index and t <= ngung[ma] + 1 <= t + 11:
                giu.append({"ma": ma, "chon_thang": x.thang, "su_kien": "ngừng giao dịch", "thang": str(ngung[ma] + 1)})
            if ma in DV["thang_chan"] and t <= DV["thang_chan"][ma] <= t + 11:
                giu.append({"ma": ma, "chon_thang": x.thang, "su_kien": "lộ lỗi giá", "thang": str(DV["thang_chan"][ma])})
    return pd.DataFrame(rows), {"so_ma_ngung_giao_dich": int(len(ngung)), "su_kien_khi_nam_giu": giu}


# ------------------------------------------------------------------ theo giai đoạn, theo năm và số liệu công bố thêm
def bang_giai_doan(ch: dict, lsm: pd.DataFrame) -> pd.DataFrame:
    """Kết quả ở các giai đoạn không chồng nhau và hai giai đoạn chính (học, dữ liệu mới)."""
    rf_t = ch["rf"]["nam"] / 12
    gd = [("Học", "2018-05", "2020-12"), ("Dữ liệu mới", "2021-01", "2026-11"), ("Dữ liệu mới, nửa đầu", "2021-01", "2023-12"),
          ("Dữ liệu mới, nửa sau", "2024-01", "2026-11"), ("Gần đây", "2025-01", "2026-11"), ("Toàn kỳ", "2018-05", "2026-11")]
    rows = []
    for ten, a, b in gd:
        x = lsm.loc[pd.Period(a, "M"):pd.Period(b, "M")]
        for cl in [CH_, "Lọc + Sharpe cao nhất", "Cấu hình hiện tại, M tắt thì bán hết", "VN-Index"]:
            k = kt.chi_so_hieu_qua(x[cl], rf_t, None if cl == "VN-Index" else x["VN-Index"])
            rows.append({"giai_doan": ten, "tu": a, "den": b, "chien_luoc": cl, **{c: k.get(c) for c in
                         ["so_thang", "tong_loi_suat", "cagr", "do_lech_nam", "sharpe", "sut_giam_lon_nhat", "t_nw_vuot_troi"]}})
    return pd.DataFrame(rows)


def so_lieu_bo_sung(ch: dict, lsm: pd.DataFrame) -> dict:
    """Các con số công bố thêm (đều tính từ dữ liệu thật; giả định có nhãn)."""
    moc, rf_t = pd.Period(ch["giai_doan"]["moc_cat"], "M"), ch["rf"]["nam"] / 12
    r, v = lsm[CH_], lsm["VN-Index"]
    moi = r.index > moc
    r0 = mo_phong(ch, cfg_mac_dinh(ch), ch["danh_muc"], ch["kiem_thu"]["che_do_m"])[0]["ls_rong"]
    kq = {"khop_voi_ket_qua_goc": bool(np.allclose(r.values, r0.reindex(r.index).values, atol=1e-6))}
    kq["gia_dinh_co_tuc_vnindex"] = []
    for d in [0.0, 0.015, 0.02]:                       # VN-Index là chỉ số giá: thử cộng cổ tức GIẢ ĐỊNH
        v_d = v + d / 12
        kq["gia_dinh_co_tuc_vnindex"].append({"co_tuc_nam": d, "cagr_vnindex_moi": kt.chi_so_hieu_qua(v_d[moi], rf_t)["cagr"],
                                              "t_moi": kt.kiem_dinh_vuot_troi(r[moi], v_d[moi])["t_nw_vuot_troi"]})
    t_moi = kt.kiem_dinh_vuot_troi(r[moi], v[moi])["t_nw_vuot_troi"]
    kq["thang_can_cho_t2"] = {"so_thang_moi": int(moi.sum()), "t_moi": t_moi, "so_thang_can": float(moi.sum() * (2 / t_moi) ** 2) if t_moi > 0 else None}
    b_nay = DV["bang_nay"].set_index("ma")
    kq["mvn"] = {"gtgd60_toi_phien_gan_nhat": float(b_nay.loc["MVN", "gtgd_60"]), "nguong": float(ch["dieu_kien_phan_tich"]["gtgd_toi_thieu"])}
    g = doc_gia(cac_ma=["MVN", "PNJ"]).sort_values("ngay")
    mvn = g[(g["ma"] == "MVN") & (g["ngay"] < pd.Timestamp("2026-12-01"))]
    kq["mvn"]["gtgd60_toi_cuoi_thang_truoc"] = float((mvn["close"] * mvn["volume"]).tail(60).mean())
    pnj = g[g["ma"] == "PNJ"].set_index("ngay")["close"]
    c25, n26 = pnj[pnj.index <= "2025-12-31"].iloc[-1], pnj[pnj.index >= "2026-01-01"]
    ngay = pnj.pct_change()[n26.index]
    sk = doc_co_tuc()
    sk = sk[sk["ma"] == "PNJ"]
    kq["pnj"] = {"gia_cuoi_2025": float(c25), "gia_ngay_cuoi": float(pnj.iloc[-1]), "ngay_cuoi": str(pnj.index.max())[:10],
                 "thay_doi_tu_dau_2026": float(pnj.iloc[-1] / c25 - 1), "phien_giam_manh_nhat": float(ngay.min()),
                 "ngay_giam_manh_nhat": str(ngay.idxmin())[:10], "so_phien_giam_tren_6_5pct": int((ngay <= -0.065).sum()),
                 "nam_bctc_dang_dung": int(b_nay.loc["PNJ", "nam_bctc"]), "su_kien_quyen": sk.tail(6).astype(str).to_dict("records")}
    return kq


def bang_doi_chieu_bctc() -> pd.DataFrame:
    """So BCTC đang dùng với số công bố của các mã trong danh mục hiện tại. Khớp = lệch dưới nửa đơn vị làm tròn của nguồn."""
    cb = pd.read_csv(DATA / "doi_chieu_cong_bo.csv")
    b = doc_bctc()
    b = b[b["ma"].isin(cb["ma"])].drop_duplicates(["ma", "nam", "mo_hinh", "ma_chi_tieu"])
    x = cb.merge(b, on=["ma", "nam", "mo_hinh", "ma_chi_tieu"], how="left")
    x["gia_tri_cong_bo"] = x["gia_tri_cong_bo"] * x["don_vi_dong"]
    x["lech_tuong_doi"] = x["gia_tri"] / x["gia_tri_cong_bo"] - 1
    x["khop"] = (x["gia_tri"] - x["gia_tri_cong_bo"]).abs() <= 1.0 * x["don_vi_dong"]
    return x[["ma", "nam", "chi_tieu", "gia_tri", "gia_tri_cong_bo", "lech_tuong_doi", "khop", "loai_nguon", "duong_dan"]]


def main() -> None:
    ch = doc_cau_hinh()
    t0 = time.time()
    with ProcessPoolExecutor(SO_TIEN_TRINH, initializer=khoi_dong) as ex:
        bang = ex.map(chay_bien_the, cac_bien_the(), chunksize=2)
        khoi_dong()
        lsm = pd.read_csv(KET_QUA / "kiem_thu_loi_suat_thang.csv")
        lsm.index = pd.PeriodIndex(lsm.pop("thang"), freq="M")
        bang_sua_loi(ch).to_csv(KET_QUA / "tac_dong_sua_loi.csv", index=False, encoding="utf-8")
        xl, sk = bang_xu_ly_du_lieu(ch)
        xl.to_csv(KET_QUA / "tac_dong_xu_ly_du_lieu.csv", index=False, encoding="utf-8")
        bang_giai_doan(ch, lsm).to_csv(KET_QUA / "kiem_thu_theo_giai_doan.csv", index=False, encoding="utf-8")
        moc = pd.Period(ch["giai_doan"]["moc_cat"], "M")
        kt.dong_gop_theo_nam(lsm.loc[lsm.index > moc, CH_], lsm["VN-Index"]).to_csv(KET_QUA / "kiem_thu_dong_gop_nam.csv", index=False, encoding="utf-8")
        bang_doi_chieu_bctc().to_csv(KET_QUA / "doi_chieu_bctc.csv", index=False, encoding="utf-8")
        kq = so_lieu_bo_sung(ch, lsm) | {"ngung_giao_dich": sk}
        pd.DataFrame(bang).to_csv(KET_QUA / "do_nhay_nguong.csv", index=False, encoding="utf-8")
    with open(KET_QUA / "bo_sung_phan_bien.json", "w", encoding="utf-8") as f:
        json.dump(kq, f, ensure_ascii=False, indent=1, default=float)
    print(f"Khớp kết quả gốc: {kq['khop_voi_ket_qua_goc']}; xong sau {time.time() - t0:.0f}s")
    sys.exit(0 if kq["khop_voi_ket_qua_goc"] else 1)


if __name__ == "__main__":
    main()
