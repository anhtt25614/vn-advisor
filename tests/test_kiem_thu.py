"""Kiểm không nhìn trước; phí cao hơn thì lợi suất thấp hơn; tập train trước tập test; bảng ablation cộng dồn khớp."""
import copy

import numpy as np
import pandas as pd

from loi import kiem_thu as kt
from loi import loc
from loi.du_bao import chia_theo_thoi_gian
from loi.du_lieu import doc_cau_hinh


def _du_lieu(seed=0, n_ma=40):
    """Lợi suất tháng giả + bảng đặc trưng theo tháng (đặc trưng tháng t chỉ dùng lợi suất tới t−1)."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2015-01", "2023-12", freq="M")
    cac_ma = [f"M{i:02d}" for i in range(n_ma)]
    ls = pd.DataFrame(rng.normal(0.01, 0.08, (len(idx), n_ma)), index=idx, columns=cac_ma)
    r_tt = ls.mean(axis=1)
    ch = doc_cau_hinh()
    dt = {}
    for t in idx[1:]:
        qk = ls.loc[:t - 1]
        b = pd.DataFrame({"ma": cac_ma, "san": "HOSE", "gia_cuoi": 1.0, "la_tai_chinh": False, "ten": "", "nganh_cap1": "",
                          "gtgd_60": 5e9, "so_thang_ls": float(len(qk)), "thang": t})
        for c in loc.so_dang_ky(ch):
            b[c["cot"]] = 1.0 * c["he_so"] * 100        # mặc định: đạt
        b["fscore_9"] = 9.0
        b["sharpe_36"] = qk.tail(36).mean().values / qk.tail(36).std().values
        dt[t] = b
    return ls, r_tt, dt, ch


def _cfg(ch):
    cfg = loc.cau_hinh_mac_dinh(ch)
    for k, v in cfg["chi_so"].items():
        v["bat"] = k in ("thanh_khoan", "sharpe")
    cfg["chi_so"]["sharpe"]["gia_tri"] = -99.0
    cfg["chi_so"]["sharpe"]["trong_so"] = 1.0
    cfg["dieu_kien"]["so_thang_toi_thieu"] = 24
    cfg["so_ma"] = 5
    return cfg


def test_khong_nhin_truoc():
    ls, r_tt, dt, ch = _du_lieu()
    p = ch["danh_muc"]
    t = pd.Period("2020-06", "M")
    a, _ = kt.mo_phong(dt, ls, r_tt, ch, _cfg(ch), p, "Chia đều", 0.003, set(), pd.Period("2017-05", "M"))
    ls2 = ls.copy()
    ls2.loc[t + 1:] = ls2.loc[t + 1:] * -3 + 0.2          # đổi mạnh dữ liệu sau t (bảng đặc trưng tới t giữ nguyên)
    a2, _ = kt.mo_phong(dt, ls2, r_tt, ch, _cfg(ch), p, "Chia đều", 0.003, set(), pd.Period("2017-05", "M"))
    pd.testing.assert_frame_equal(a.loc[:t], a2.loc[:t])
    assert not a.loc[t + 1:].equals(a2.loc[t + 1:])


def test_phi_cao_loi_suat_thap():
    ls, r_tt, dt, ch = _du_lieu(1)
    p = ch["danh_muc"]
    kq = [(1 + kt.mo_phong(dt, ls, r_tt, ch, _cfg(ch), p, "Chia đều", phi, set(), pd.Period("2017-05", "M"))[0]["ls_rong"]).prod()
          for phi in (0.001, 0.003, 0.005)]
    assert kq[0] > kq[1] > kq[2]


def test_train_truoc_test():
    idx = pd.period_range("2016-01", "2023-12", freq="M")
    dai = pd.DataFrame({"thang": np.repeat(idx, 3), "ma": list("ABC") * len(idx), "ls_muc_tieu": 0.0})
    tr, te = chia_theo_thoi_gian(dai, pd.Period("2020-12", "M"), 1)
    assert tr["thang"].max() < te["thang"].min()
    assert (te["thang"].min() - tr["thang"].max()).n >= 2       # cách ít nhất 1 tháng
    assert tr["thang"].max() <= pd.Period("2020-12", "M")


def test_ablation_cong_don():
    rng = np.random.default_rng(3)
    idx = pd.period_range("2018-05", "2023-12", freq="M")
    thu_tu = ["Chia đều toàn bộ nhóm đủ điều kiện", "Lọc + Chia đều", "Lọc + Rủi ro thấp nhất", "Lọc + Sharpe cao nhất"]
    chuoi = {t: pd.Series(rng.normal(0.01, 0.05, len(idx)), index=idx) for t in thu_tu}
    r_tt = pd.Series(rng.normal(0.008, 0.05, len(idx)), index=idx)
    chuoi["VN-Index"] = r_tt
    hq = kt.theo_pha(chuoi, pd.Period("2020-12", "M"), 0.004, r_tt, {})
    ab = kt.bang_ablation(hq, thu_tu, "Toàn kỳ")
    assert abs(ab["cagr_tang_them"].sum() - (ab["cagr"].iloc[-1] - ab["cagr"].iloc[0])) < 1e-12
    assert abs(ab["sharpe_tang_them"].sum() - (ab["sharpe"].iloc[-1] - ab["sharpe"].iloc[0])) < 1e-12
    assert set(hq["pha"]) == {"Học (≤ mốc cắt)", "Dữ liệu mới (> mốc cắt)", "Toàn kỳ"}

def test_cong_tac_m_lich_su_khop_va_khong_nhin_truoc():
    """Lịch sử công tắc M khớp hàm cong_tac_m từng tháng; tháng t chỉ dùng giá tới t−1; kiểm chứng tính đúng trên dữ liệu giả."""
    from loi import khuyen_nghi as kn
    rng = np.random.default_rng(1)
    ngay = pd.bdate_range("2015-01-01", "2020-12-31")
    gia = 1000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(ngay))))
    chi_so = pd.DataFrame({"ma": "VNINDEX", "ngay": ngay, "close": gia})
    lsm = kn.lich_su_cong_tac_m(chi_so, 10)
    for t in ["2016-03", "2018-07", "2020-12"]:
        m = kn.cong_tac_m(chi_so, pd.Period(t, "M"), 10)
        r = lsm[lsm["thang"] == t].iloc[0]
        assert bool(r["bat"]) == m["bat"] and np.isclose(r["ma_thang_truoc"], m["ma"])
    # đổi giá của tháng t không được làm đổi trạng thái của chính tháng t
    chi_so2 = chi_so.copy()
    chi_so2.loc[chi_so2["ngay"].dt.to_period("M") == pd.Period("2019-05", "M"), "close"] *= 3
    lsm2 = kn.lich_su_cong_tac_m(chi_so2, 10)
    assert lsm.set_index("thang").loc["2019-05", "bat"] == lsm2.set_index("thang").loc["2019-05", "bat"]
    kc = kn.kiem_chung_cong_tac_m(lsm, 0.004)
    assert kc["so_thang"] == len(lsm) and 0 <= kc["ty_le_bat"] <= 1
    assert kc["theo_cong_tac_m"]["sut_giam_lon_nhat"] <= 0 and kc["mua_va_giu_vnindex"]["sut_giam_lon_nhat"] <= 0


def test_xem_thu_m_bat_chi_doi_dieu_kien_6():
    """Xem thử GIẢ ĐỊNH M bật: áp lại luật trên bảng CSV phải tái tạo đúng kết quả gốc; giả định chỉ có thể biến Giữ thành Mua."""
    from loi import khuyen_nghi as kn
    p = doc_cau_hinh()["khuyen_nghi"]
    k = pd.DataFrame({"dk1_thanh_khoan": ["True", "True", "False", "True"], "dk2_fscore": ["True", "", "True", "False"],
                      "dk3_buffett": ["True", "", "True", "False"], "dk4_beta_sharpe": [True, True, True, False],
                      "dk5_ky_thuat": [True, True, True, False], "dk6_cong_tac_m": [False] * 4,
                      "fscore_ty_le": [0.8, np.nan, 0.8, 0.5]})
    k["dk2_fscore"] = k["dk2_fscore"].replace("", np.nan)
    k["dk3_buffett"] = k["dk3_buffett"].replace("", np.nan)
    goc = kn.ra_quyet_dinh(kn.chuan_hoa_dieu_kien(k), p)
    assert (goc["khuyen_nghi"] != "Mua").all()                       # M tắt thì không có Mua
    x = kn.xem_thu_m_bat(k, p)
    assert list(x["khuyen_nghi"]) == ["Mua", "Mua", "Tránh", "Giữ"]
    assert ((goc["khuyen_nghi"] == "Tránh") == (x["khuyen_nghi"] == "Tránh")).all()   # Tránh không đổi
