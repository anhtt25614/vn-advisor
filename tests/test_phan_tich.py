"""Kiểm VaR đúng công thức; RSI/MA khớp tính tay trên 20 số; mô phỏng α = 0,01, β = 1,2 khôi phục được;
hiệu chỉnh Benjamini-Hochberg khớp phép tính tay nhỏ."""
import numpy as np
import pandas as pd

from loi.chi_so import (bang_capm, hieu_chinh_bh, hoi_quy_capm, ma, rsi, sut_giam_toi_da, tssl_don, tssl_log, var_lich_su,
                        var_tham_so)


def test_var_cong_thuc():
    mu, sigma = 0.01, 0.05
    x = pd.Series(np.random.default_rng(1).normal(mu, sigma, 200_000))
    assert abs(var_tham_so(x, 1.645) - (-(x.mean() - 1.645 * x.std(ddof=1)))) < 1e-12
    assert abs(var_tham_so(x, 1.645) - (-(mu - 1.645 * sigma))) < 1e-3
    assert abs(var_lich_su(x, 0.95) - (-(mu - 1.6449 * sigma))) < 2e-3
    nho = pd.Series([-0.10, -0.05, 0.0, 0.02, 0.03, 0.05, 0.07, 0.08, 0.10, 0.12])
    assert abs(var_lich_su(nho, 0.90) - (-np.percentile(nho, 10))) < 1e-12


GIA20 = pd.Series([10, 11, 12, 11, 10, 11, 13, 14, 13, 12, 13, 14, 15, 14, 13, 14, 16, 17, 16, 15], dtype=float)


def test_ma_tinh_tay():
    assert ma(GIA20, 5).iloc[4] == (10 + 11 + 12 + 11 + 10) / 5
    assert ma(GIA20, 5).iloc[-1] == (14 + 16 + 17 + 16 + 15) / 5
    assert np.isnan(ma(GIA20, 5).iloc[3])


def test_rsi_tinh_tay_wilder():
    n = 14
    d = GIA20.diff().iloc[1:].tolist()
    tang = [max(x, 0) for x in d]
    giam = [max(-x, 0) for x in d]
    at, ag = tang[0], giam[0]                    # trung bình mũ Wilder khởi từ phần tử đầu
    gia_tri = [None]
    for t, g in zip(tang[1:], giam[1:]):
        at = at + (t - at) / n
        ag = ag + (g - ag) / n
        gia_tri.append(100.0 if ag == 0 else 100 - 100 / (1 + at / ag))
    tinh = rsi(GIA20, n)
    assert abs(tinh.iloc[-1] - gia_tri[-1]) < 1e-9
    assert np.isnan(tinh.iloc[n - 1])


def test_tssl_va_drawdown():
    assert abs(tssl_don(10000, 11000, 0.0015, 0.0015, 0.001, 500) - (11000 - 10000 - 15 - 16.5 - 11 + 500) / 10000) < 1e-12
    assert abs(tssl_log(100, 110) - np.log(1.1)) < 1e-12
    assert abs(sut_giam_toi_da(pd.Series([0.1, -0.5, 0.2])) - (-0.5)) < 1e-12


def test_khoi_phuc_alpha_beta():
    rng = np.random.default_rng(7)
    n = 600
    idx = pd.period_range("1970-01", periods=n, freq="M")
    rf = 0.004
    rm = pd.Series(rng.normal(0.008, 0.05, n), index=idx)
    ri = rf + 0.01 + 1.2 * (rm - rf) + rng.normal(0, 0.02, n)
    kq = hoi_quy_capm(ri, rm, rf, 3, 36)
    assert abs(kq["alpha_thang"] - 0.01) < 0.003
    assert abs(kq["beta"] - 1.2) < 0.05
    assert kq["p_jarque_bera"] > 0.01
    assert abs(kq["tb_phan_du"]) < 1e-10
    assert 1.6 < kq["durbin_watson"] < 2.4


def test_bh_tinh_tay():
    # p = [0,01; 0,04; 0,03; 0,20], m = 4. Sắp tăng: 0,01 0,03 0,04 0,20 -> p·m/i = 0,04 0,06 0,0533 0,20
    # lấy min dồn từ cuối: 0,04 0,0533 0,0533 0,20 -> trả về đúng thứ tự gốc
    kq = hieu_chinh_bh([0.01, 0.04, 0.03, 0.20])
    assert np.allclose(kq, [0.04, 0.16 / 3, 0.16 / 3, 0.20])


def test_bh_khong_nho_hon_p_tho():
    rng = np.random.default_rng(3)
    idx = pd.period_range("2000-01", periods=120, freq="M")
    rm = pd.Series(rng.normal(0.01, 0.05, 120), index=idx)
    ls = pd.DataFrame({f"M{i}": 0.003 + 1.0 * (rm - 0.003) + rng.normal(0, 0.05, 120) for i in range(50)}, index=idx)
    b = bang_capm(ls, rm, 0.003, 3, 36, 0.05)
    assert (b["p_alpha_bh"] >= b["p_alpha"] - 1e-12).all()
    assert b["alpha_co_y_nghia_bh"].sum() <= b["alpha_co_y_nghia_tho"].sum()
