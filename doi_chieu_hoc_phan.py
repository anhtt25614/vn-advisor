"""Đối chiếu dữ liệu của nhóm với hai tệp dữ liệu học phần (Excel). Chạy sau phan_tich_bo_sung.py, cần mạng để lấy giá gốc.

Cách chạy:  .venv\\Scripts\\python.exe doi_chieu_hoc_phan.py "<Data ve F1.xlsx>" "<Ri, Rm, Rf 3 sàn.xlsx>"
Ghi:  ket_qua/doi_chieu_hoc_phan.csv   – từng đại lượng: số ô so được, số ô khớp, cách tính
      ket_qua/doi_chieu_hoc_phan.json  – số mã phủ được, Rf bình quân, kết quả giai đoạn học khi thay lợi suất học phần
Hai tệp Excel không chép vào dự án. Kết quả chỉ để đối chiếu, không đổi dữ liệu hay tham số mặc định.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

import phan_tich_bo_sung as bs
from loi import chi_so as cs
from loi import kiem_thu as kt
from loi.du_lieu import KET_QUA, doc_bctc, doc_cau_hinh, doc_chi_so, doc_gia

SAI_SO_LS, SAI_SO_TL = 0.001, 0.001      # 0,1 điểm phần trăm; 0,1% giá trị
MA_KIEM_GIA_GOC = ["FPT", "REE", "DHG", "NT2", "TLG", "DMC", "VNM", "PNJ"]   # sáu mã danh mục từng giữ tới 2020, thêm VNM và PNJ
URL_GIA = "https://api-finfo.vndirect.com.vn/v4/stock_prices"


def dong(dai_luong: str, cach_tinh: str, ky: str, a: pd.Series, b: pd.Series, sai_so: float, tuong_doi: bool = False) -> dict:
    """Một dòng đối chiếu; chỉ tính các ô cả hai bên đều có."""
    x = pd.DataFrame({"a": a, "b": b}).replace([np.inf, -np.inf], np.nan).dropna()
    lech = (x["a"] / x["b"] - 1).abs() if tuong_doi else (x["a"] - x["b"]).abs()
    k = int((lech <= sai_so).sum())
    return {"dai_luong": dai_luong, "cach_tinh": cach_tinh, "ky": ky, "so_o": len(x), "so_khop": k, "ty_le": k / len(x)}


def ls_trong_thang(gia: pd.DataFrame) -> pd.Series:
    """Lợi suất theo cách của tệp học phần: giá phiên cuối tháng / giá phiên đầu tháng − 1. Chỉ mục (mã, tháng)."""
    g = gia[gia["close"] > 0].sort_values(["ma", "ngay"])
    q = g.groupby(["ma", g["ngay"].dt.to_period("M").rename("thang")])["close"].agg(["first", "last"])
    return q["last"] / q["first"] - 1


def doc_ri(cac_trang: dict) -> pd.Series:
    """Ba trang Ri (HOSE, HNX, UPCoM) thành một chuỗi (mã, tháng). Ô 0 bị bỏ: tệp dùng 0 cho cả tháng không giao dịch."""
    ra = []
    for ten, d in cac_trang.items():
        if ten.startswith("Ri "):
            x = d.iloc[1:, 1:].apply(pd.to_numeric, errors="coerce")
            x.columns = [str(m).strip() for m in d.iloc[0, 1:]]
            x.index = pd.PeriodIndex(pd.to_datetime(d.iloc[1:, 0]), freq="M", name="thang")
            ra.append(x.rename_axis(columns="ma").unstack())
    r = pd.concat(ra)
    return r.where(r != 0)


def gia_goc(ma: str) -> pd.DataFrame:
    """Giá đóng cửa CHƯA điều chỉnh 2016–2020 từ VNDirect."""
    rows, trang = [], 1
    while True:
        j = requests.get(URL_GIA, params={"q": f"code:{ma}~date:gte:2016-01-01~date:lte:2020-12-31", "size": 600, "page": trang, "sort": "date:asc"},
                         headers={"User-Agent": "Mozilla/5.0"}, timeout=30).json()
        rows += j["data"]
        if len(j["data"]) < 600:                      # trang cuối; tổng số dòng chỉ có ở trang đầu
            break
        trang += 1
    d = pd.DataFrame(rows).drop_duplicates("date")
    return pd.DataFrame({"ma": ma, "ngay": pd.to_datetime(d["date"]), "close": d["close"]})


def thay_loi_suat(ls_hp: pd.Series) -> dict:
    """Giữ nguyên mã, tỷ trọng, công tắc M; chỉ thay lợi suất nắm giữ 2016–2020 bằng số của tệp học phần."""
    bs.khoi_dong()
    ch = doc_cau_hinh()
    cu = bs.DV["ls_giu"]
    moi = ls_hp.unstack("ma").reindex(index=cu.index, columns=cu.columns)
    moc = pd.Period(ch["giai_doan"]["moc_cat"], "M")
    ra = {}
    for ten, l in (("gia_dieu_chinh", cu), ("hoc_phan", moi.fillna(cu))):
        r = bs.mo_phong(ch, bs.cfg_mac_dinh(ch), ch["danh_muc"], ch["kiem_thu"]["che_do_m"], ls_giu=l)[0]["ls_rong"]
        ra[ten] = kt.chi_so_hieu_qua(r[r.index <= moc], ch["rf"]["nam"] / 12, bs.DV["r_tt"])["cagr"]
    return ra


def main(tep_f1: str, tep_ri: str) -> None:
    trang = pd.read_excel(tep_ri, sheet_name=None, header=None)
    rows = []
    # chỉ số thị trường
    c = doc_chi_so()
    ls_cs = ls_trong_thang(c)
    for ten, ma, nhan in (("Rm VN-Index", "VNINDEX", "Lợi suất tháng VN-Index"), ("Rm HNX-Index", "HNXINDEX", "Lợi suất tháng HNX-Index")):
        d = trang[ten]
        r = pd.Series(pd.to_numeric(d.iloc[3:, 8], errors="coerce").values, index=pd.to_datetime(d.iloc[3:, 7], errors="coerce").dt.to_period("M")).dropna()
        b = ls_cs[ma]
        rows.append(dong(nhan, "Phiên cuối / phiên đầu tháng", "2/2016–12/2020", r[r.index >= pd.Period("2016-02", "M")], b, SAI_SO_LS))
    # cổ phiếu
    ri = doc_ri(trang)
    gia = doc_gia(cot=["ma", "ngay", "close"])
    gia = gia[gia["ngay"] < "2021-01-01"]
    rows.append(dong("Lợi suất tháng cổ phiếu, giá đã điều chỉnh", "Phiên cuối / phiên đầu tháng", "1/2016–12/2020", ri, ls_trong_thang(gia), SAI_SO_LS))
    kiem = ri[ri.index.get_level_values("ma").isin(MA_KIEM_GIA_GOC)]
    rows.append(dong("Như trên, riêng tám mã", "Giá đã điều chỉnh", "1/2016–12/2020", kiem, ls_trong_thang(gia[gia["ma"].isin(MA_KIEM_GIA_GOC)]), SAI_SO_LS))
    with ThreadPoolExecutor(4) as ex:
        goc = ls_trong_thang(pd.concat(ex.map(gia_goc, MA_KIEM_GIA_GOC)))
    rows.append(dong("Như trên, riêng tám mã", "Giá chưa điều chỉnh", "1/2016–12/2020", kiem, goc, SAI_SO_LS))
    lech = pd.DataFrame({"a": kiem, "b": goc}).dropna()
    print("lệch với giá gốc:", lech[(lech["a"] - lech["b"]).abs() > SAI_SO_LS].reset_index().to_string())
    # báo cáo tài chính
    f = pd.read_excel(tep_f1)
    f.columns = [str(x).strip() for x in f.columns]
    f["ID"] = f["ID"].astype(str).str.strip()
    f = f.drop_duplicates(["ID", "Year"]).set_index(["ID", "Year"])
    x = cs.tinh_chi_so(cs.bang_chi_tieu(doc_bctc())).set_index(["ma", "nam"]).reindex(f.index)
    for nhan, cach, a, b, td in (("Tổng tài sản", "Size là logarit tự nhiên của tổng tài sản", np.exp(f["Size"]), x["tts"], True),
                                 ("Nợ phải trả/tổng tài sản", "Cuối năm", f["Lev"], x["no_tren_ts"], False),
                                 ("Hệ số thanh toán hiện hành", "Tài sản ngắn hạn/nợ ngắn hạn", f["Liq"], x["thanh_toan"], True),
                                 ("ROA", "LNST công ty mẹ/tổng tài sản bình quân", f["ROA"], x["lnst_me"] / ((x["tts"] + x["tts_dau"]) / 2), False)):
        rows.append(dong(nhan, cach, "2012–2022", a, b, SAI_SO_TL, td))
    # lãi suất phi rủi ro
    d = trang["Rf VN bond 10 y"]
    rf = pd.Series(pd.to_numeric(d.iloc[3:, 8], errors="coerce").values, index=pd.to_datetime(d.iloc[3:, 6], errors="coerce").dt.to_period("M")).dropna()
    ma_hp, ma_nhom = set(ri.index.get_level_values("ma")), set(gia["ma"])
    kq = {"so_ma_ri": len(ma_hp), "so_ma_ri_co_o_nhom": len(ma_hp & ma_nhom), "ma_thieu": sorted(ma_hp - ma_nhom), "so_ma_f1": int(f.index.get_level_values(0).nunique()),
          "rf_bq_2016_2020": float(rf["2016-01":"2020-12"].mean()), "rf_bq_kiem_thu_hoc": float(rf["2018-05":"2020-12"].mean()), "cagr_hoc": thay_loi_suat(ri)}
    pd.DataFrame(rows).to_csv(KET_QUA / "doi_chieu_hoc_phan.csv", index=False, encoding="utf-8")
    (KET_QUA / "doi_chieu_hoc_phan.json").write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).to_string())
    print(json.dumps(kq, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Cần hai đường dẫn: tệp chỉ số tài chính và tệp Ri, Rm, Rf.")
    main(sys.argv[1], sys.argv[2])
