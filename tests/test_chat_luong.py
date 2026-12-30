"""Kiểm bảng giả có lỗi cài sẵn (dòng lặp, nhảy giá 40%, CFO đảo dấu) phải bị bắt đúng."""
import numpy as np
import pandas as pd

from loi import chat_luong as cl
from loi.chi_so import tinh_chi_so
from loi.du_lieu import gia_cuoi_thang, loi_suat_don


def _gia_gia():
    ngay = pd.bdate_range("2024-01-01", "2024-03-29")
    a = pd.DataFrame({"ma": "AAA", "ngay": ngay, "close": 10000.0, "volume": 1000.0})
    b = pd.DataFrame({"ma": "BBB", "ngay": ngay, "close": 20000.0, "volume": 1000.0})
    b.loc[b.index[30]:, "close"] = 28000.0          # nhảy +40% trong một phiên
    df = pd.concat([a, b, a.iloc[[5]]], ignore_index=True)  # dòng lặp AAA
    for c in ["open", "high", "low"]:
        df[c] = df["close"]
    return df


def test_bat_dong_lap():
    dong, chan = cl.kt_dong_lap(_gia_gia(), ["ma", "ngay"], "Giá")
    assert dong["so_loi"] == 2 and chan == {"AAA"} and dong["muc_do"] == "NẶNG"


def test_bat_nhay_gia_40():
    dong, loi = cl.kt_nhay_gia(_gia_gia().drop_duplicates(["ma", "ngay"]), 0.30)
    assert dong["so_loi"] == 1 and loi["ma"].tolist() == ["BBB"] and abs(loi["bien"].iloc[0] - 0.40) < 1e-9


def test_ls_thang_100_chi_chan_khi_co_nhay_gia_ngay():
    """BBB nhảy +40% trong 1 phiên rồi tháng đó > 100% -> chặn; CCC tăng dồn 7%/phiên (trong biên độ) > 100% -> chỉ cảnh báo."""
    ngay = pd.bdate_range("2024-01-01", "2024-03-29")
    b = pd.DataFrame({"ma": "BBB", "ngay": ngay, "close": 10000.0, "volume": 1000.0})
    b.loc[(b["ngay"] >= "2024-02-01"), "close"] = 14000.0
    b.loc[(b["ngay"] >= "2024-02-15"), "close"] = 21000.0       # tháng 2: +110%, có phiên +40%, +50%
    c = pd.DataFrame({"ma": "CCC", "ngay": ngay, "close": 10000.0, "volume": 1000.0})
    thang2 = c["ngay"].dt.month == 2
    c.loc[thang2, "close"] = 10000.0 * 1.07 ** np.arange(1, thang2.sum() + 1)   # +7%/phiên, cả tháng > 100%
    c.loc[c["ngay"].dt.month == 3, "close"] = c.loc[thang2, "close"].iloc[-1]
    g = pd.concat([b, c], ignore_index=True)
    _, nhay = cl.kt_nhay_gia(g, 0.30)
    ls = loi_suat_don(gia_cuoi_thang(g, ngay_cuoi=pd.Timestamp("2024-03-29")))
    assert ls.loc[pd.Period("2024-02", "M"), "CCC"] > 1 and ls.loc[pd.Period("2024-02", "M"), "BBB"] > 1
    (nang, nhe), chan = cl.kt_ls_thang(ls, 1.0, nhay)
    assert chan == {"BBB"} and nang["muc_do"] == "NẶNG" and nhe["muc_do"] == "CẢNH BÁO" and "CCC" in nhe["ma_lien_quan"]


def test_bat_cfo_dao_dau():
    ct = pd.DataFrame({"ma": ["X", "Y"], "nam": [2023, 2023], "cfo": [-50.0, 50.0], "cfi": [-20.0, -20.0],
                       "cff": [-10.0, -10.0], "tien_dau_ky": [100.0, 100.0], "tien_cuoi_ky": [120.0, 120.0],
                       "anh_huong_ty_gia": [0.0, 0.0]})
    # X: thực tế tiền tăng 20 = 50 − 20 − 10 nhưng CFO ghi −50 (đảo dấu); Y đúng
    (r_dao, r_lech), chan = cl.kt_dong_tien(ct, 0.01)
    assert chan == {("X", 2023)} and r_dao["so_loi"] == 1 and r_lech["so_loi"] == 0


def test_bat_can_doi_lech_va_bien_gop_trung():
    ct = pd.DataFrame({"ma": ["A", "B"], "nam": [2023, 2023], "tts": [100.0, 100.0], "npt": [40.0, 40.0],
                       "vcsh": [60.0, 50.0], "nci_ngoai_vcsh": [np.nan, np.nan]})
    _, chan = cl.kt_can_doi(ct, 0.01)
    assert chan == {("B", 2023)}
    cs = pd.DataFrame({"ma": list("ABCDEF"), "nam": 2023, "bien_gop": 0.25})
    _, nam = cl.kt_bien_gop_trung(cs)
    assert nam == {2023}


def test_thang_khong_giao_dich_la_thieu():
    ngay = pd.bdate_range("2024-01-01", "2024-04-30")
    g = pd.DataFrame({"ma": "A", "ngay": ngay, "close": 10.0, "volume": 100.0})
    g.loc[g["ngay"].dt.month == 2, "volume"] = 0     # tháng 2 không giao dịch
    ls = loi_suat_don(gia_cuoi_thang(g, ngay_cuoi=pd.Timestamp("2024-04-30")))
    assert np.isnan(ls.loc[pd.Period("2024-02", "M"), "A"]) and np.isnan(ls.loc[pd.Period("2024-03", "M"), "A"])
    assert ls.loc[pd.Period("2024-04", "M"), "A"] == 0


def test_chi_so_dung_tai_san_dau_nam():
    ct = pd.DataFrame({"ma": "A", "nam": [2022, 2023], "tts": [100.0, 200.0], "lnst": [10.0, 30.0], "lnst_me": [10.0, 30.0],
                       "vcsh": [50.0, 70.0], "nci_trong_vcsh": [0.0, 0.0], "cfo": [5.0, 40.0], "vay_dh": [0.0, 0.0],
                       "tsnh": [50.0, 60.0], "nnh": [25.0, 30.0], "ln_gop": [20.0, 50.0], "dt_thuan": [100.0, 200.0],
                       "npt": [50.0, 130.0], "von_gop": [10000.0, 10000.0]})
    cs = tinh_chi_so(ct).set_index("nam")
    assert cs.loc[2023, "roa"] == 30 / 100 and cs.loc[2023, "roe"] == 30 / 60 and np.isnan(cs.loc[2022, "roa"])
