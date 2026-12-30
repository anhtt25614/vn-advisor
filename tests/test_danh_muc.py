"""Kiểm GMV hai tài sản w1 = σ2²/(σ1²+σ2²); tổng tỷ trọng = 1 và trong [sàn, trần]; đóng góp rủi ro cộng 100%;
Ledoit-Wolf xác định dương và số điều kiện ≤ mẫu; lô bội 100 và tổng ≤ vốn; bootstrap tái lập theo seed."""
import numpy as np
import pandas as pd

from loi import danh_muc as dm
from loi.du_lieu import doc_cau_hinh


def test_gmv_hai_tai_san():
    s1, s2 = 0.20, 0.10
    cov = pd.DataFrame([[s1 ** 2, 0], [0, s2 ** 2]], index=["A", "B"], columns=["A", "B"])
    w, tt = dm.toi_uu(lambda w: w @ cov.values @ w, 2, 0.0, 1.0, 3, 42)
    assert tt["hoi_tu"] and abs(w[0] - s2 ** 2 / (s1 ** 2 + s2 ** 2)) < 1e-5
    assert abs(dm.gmv_giai_tich(cov)[0] - s2 ** 2 / (s1 ** 2 + s2 ** 2)) < 1e-12


def _ls(n=60, k=8, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2019-01", periods=n, freq="M")
    m = pd.Series(rng.normal(0.01, 0.05, n), index=idx)
    ls = pd.DataFrame({f"M{i}": 0.002 * i + (0.6 + 0.1 * i) * m + rng.normal(0, 0.06, n) for i in range(k)}, index=idx)
    return ls, m


def test_rang_buoc_va_dong_gop_rui_ro():
    p = dict(doc_cau_hinh()["danh_muc"])
    ls, m = _ls()
    kq = dm.xay_danh_muc(ls, m, 0.0486, p)
    for c in dm.PHUONG_AN:
        w = kq["ty_trong"][c]
        assert abs(w.sum() - 1) < 1e-9
        assert (w >= p["san"] - 1e-9).all() and (w <= p["tran"] + 1e-9).all()
        assert abs(dm.dong_gop_rui_ro(w.values, kq["cov"]).sum() - 1) < 1e-9
    hs = kq["hieu_suat"]
    assert hs.loc["Rủi ro thấp nhất", "do_lech"] <= hs.loc["Chia đều", "do_lech"] + 1e-9
    assert hs.loc["Sharpe cao nhất", "sharpe"] >= hs.loc["Chia đều", "sharpe"] - 1e-9
    gt = dm.giai_thich(kq["ty_trong"]["Sharpe cao nhất"], kq, 0.0486, p["san"], p["tran"])
    assert set(gt["rang_buoc_cham"]) <= {"trần", "sàn", ""}


def test_ledoit_wolf():
    ls, _ = _ls(n=40, k=20, seed=2)                     # ít tháng so với số mã: ma trận mẫu kém điều kiện
    lw = dm.uoc_luong_sigma(ls, "ledoit_wolf")
    mau = dm.uoc_luong_sigma(ls, "mau")
    assert np.all(np.linalg.eigvalsh(lw.values) > 0)
    assert np.linalg.cond(lw.values) <= np.linalg.cond(mau.values)


def test_lo_100():
    w = pd.Series({"A": 0.4, "B": 0.3, "C": 0.2, "D": 0.1})
    gia = pd.Series({"A": 23450.0, "B": 51200.0, "C": 8760.0, "D": 105000.0})
    bang, tien = dm.quy_doi_lo(w, gia, 1e9, 100)
    assert (bang["so_cp"] % 100 == 0).all()
    assert bang["gia_tri"].sum() + tien == 1e9 or abs(bang["gia_tri"].sum() + tien - 1e9) < 1e-3
    assert bang["gia_tri"].sum() <= 1e9 and tien >= 0
    assert tien < (gia * 100).min()                     # không còn đủ tiền mua thêm lô nào


def test_bootstrap_tai_lap():
    p = dict(doc_cau_hinh()["danh_muc"], so_lan_bootstrap=15)
    ls, m = _ls(k=5)
    a = dm.bootstrap_ty_trong(ls, m, 0.0486, p, "Sharpe cao nhất")
    b = dm.bootstrap_ty_trong(ls, m, 0.0486, p, "Sharpe cao nhất")
    pd.testing.assert_frame_equal(a, b)
    assert np.allclose(a.sum(axis=1), 1)
    c = dm.bootstrap_ty_trong(ls, m, 0.0486, dict(p, seed=7), "Sharpe cao nhất")
    assert not np.allclose(a.values, c.values)


def test_canh_bao_rang_buoc():
    assert dm.kiem_rang_buoc(21, 0.05, 0.40) is not None
    assert dm.kiem_rang_buoc(2, 0.05, 0.40) is not None
    assert dm.kiem_rang_buoc(10, 0.05, 0.40) is None
