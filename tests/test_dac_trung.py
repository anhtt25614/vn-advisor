"""Kiểm bảng đặc trưng theo thời điểm.
- BCTC 2019 chỉ xuất hiện từ tháng 5/2020 (tháng 3/2020 và 4/2020 KHÔNG thấy).
- Đổi giá SAU tháng t thì các dòng tới tháng t không đổi (dòng t chỉ dùng dữ liệu tới cuối t−1)."""
import numpy as np
import pandas as pd

from loi.chi_so import bang_dac_trung, dac_trung_gia_ngay
from loi.du_lieu import gia_cuoi_thang, loi_suat_don

P_KT = {"ma_ngan": 20, "ma_dai": 50, "rsi": 14}


def _gia(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ngay = pd.bdate_range("2016-01-01", "2021-06-30")
    kq = []
    for ma in ["AAA", "BBB", "CCC"]:
        close = 10000 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(ngay))))
        kq.append(pd.DataFrame({"ma": ma, "ngay": ngay, "close": close, "volume": rng.integers(50_000, 200_000, len(ngay)).astype(float)}))
    return pd.concat(kq, ignore_index=True)


def _cs_nam() -> pd.DataFrame:
    # giá trị "roe" mã hoá năm để biết dòng đang dùng BCTC năm nào
    return pd.DataFrame([{"ma": m, "nam": n, "roe": n / 10000} for m in ["AAA", "BBB", "CCC"] for n in range(2014, 2021)])


def _bang(gia: pd.DataFrame) -> pd.DataFrame:
    ls = loi_suat_don(gia_cuoi_thang(gia, ngay_cuoi=gia["ngay"].max()))
    r_tt = ls.mean(axis=1)
    gt = dac_trung_gia_ngay(gia, P_KT, 60, 30)
    return bang_dac_trung(ls, r_tt, gt, _cs_nam(), 0.004, 5, 36, 24)


def test_bctc_2019_chi_tu_thang_5_2020():
    b = _bang(_gia())
    x = b[b["ma"] == "AAA"].set_index("thang")
    assert x.loc[pd.Period("2020-03", "M"), "nam_bctc"] == 2018
    assert x.loc[pd.Period("2020-04", "M"), "nam_bctc"] == 2018
    assert x.loc[pd.Period("2020-05", "M"), "nam_bctc"] == 2019
    assert abs(x.loc[pd.Period("2020-04", "M"), "roe"] - 2018 / 10000) < 1e-6
    assert abs(x.loc[pd.Period("2020-05", "M"), "roe"] - 2019 / 10000) < 1e-6
    assert b.loc[b["nam_bctc"] == 2019, "thang"].min() == pd.Period("2020-05", "M")


def test_doi_gia_sau_t_khong_doi_dong_t():
    g1 = _gia()
    t = pd.Period("2020-07", "M")                       # dòng tháng 7/2020 dùng dữ liệu tới hết 30/6/2020
    g2 = g1.copy()
    sau = g2["ngay"] > pd.Timestamp("2020-06-30")
    g2.loc[sau, "close"] *= 2.5                          # đổi mạnh giá từ 1/7/2020
    g2.loc[sau, "volume"] *= 0.1
    a, b = _bang(g1), _bang(g2)
    cot = [c for c in a.columns if c not in ("thang", "ma")]
    ta = a[a["thang"] <= t].set_index(["thang", "ma"])[cot]
    tb = b[b["thang"] <= t].set_index(["thang", "ma"])[cot]
    pd.testing.assert_frame_equal(ta, tb)
    # và dữ liệu sau t thì có đổi (bài kiểm có tác dụng)
    sa = a[a["thang"] > t].set_index(["thang", "ma"])["gia_cuoi"]
    sb = b[b["thang"] > t].set_index(["thang", "ma"])["gia_cuoi"]
    assert not np.allclose(sa.values, sb.values)


def test_co_thang_hien_tai_sau_thang_cuoi():
    b = _bang(_gia())
    assert b["thang"].max() == pd.Period("2021-07", "M")  # giá tới 6/2021 -> tháng hiện tại 7/2021
