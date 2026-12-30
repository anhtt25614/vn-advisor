"""Bài kiểm cho các điểm sửa theo phiếu nhận xét 29/12/2026: chặn mã theo thời điểm, mã ngừng giao dịch, trần tỷ trọng khi ít mã,
công tắc M có phí, thanh khoản tới phiên gần nhất, cảnh báo danh mục, câu hỏi ngoài phạm vi."""
import json

import numpy as np
import pandas as pd
import pytest

from loi import chat_luong as cl
from loi import danh_muc as dm
from loi import kiem_thu as kt
from loi.du_lieu import KET_QUA, doc_cau_hinh, doc_gia, loi_suat_nam_giu, ma_ngung_giao_dich

co_kq = pytest.mark.skipif(not (KET_QUA / "tom_tat.json").exists(), reason="cần chạy chay_pipeline.py trước")
P = lambda x: pd.Period(x, "M")


def _dau_vao(so_ma=2):
    """Thị trường giả: 5 mã, 40 tháng; bộ lọc tắt hết chỉ số nên mã nào đủ điều kiện cũng được chọn."""
    ch = doc_cau_hinh()
    thang = pd.period_range("2016-01", periods=40, freq="M")
    rng = np.random.default_rng(1)
    ma = [f"M{i}" for i in range(so_ma)]
    ls = pd.DataFrame(rng.normal(0.01, 0.05, (40, so_ma)), index=thang, columns=ma)
    r_tt = pd.Series(rng.normal(0.008, 0.04, 40), index=thang)
    cfg = {"dieu_kien": {"san": ["HOSE"], "gtgd_toi_thieu": 1e9, "so_thang_toi_thieu": 24}, "so_ma": 10,
           "chi_so": {c["id"]: {"bat": c["id"] == "thanh_khoan", "gia_tri": c["mac_dinh"], "trong_so": 1.0} for c in ch["so_dang_ky_chi_so"]}}
    t = P("2018-05")
    bang = pd.DataFrame({c["cot"]: np.nan for c in ch["so_dang_ky_chi_so"]}, index=range(so_ma))
    bang = bang.assign(ma=ma, thang=t, san="HOSE", gtgd_60=5e9, so_thang_ls=28.0, la_tai_chinh=False, gia_cuoi=10000.0)
    return ch, cfg, ls, r_tt, {t: bang}, t


def _chay(ch, cfg, ls, r_tt, dt, t, **k):
    chan = k.pop("chan", set())
    phi = k.pop("phi", 0.0)
    return kt.mo_phong(dt, ls, r_tt, ch, cfg, ch["danh_muc"], "Chia đều", phi, chan, t, t + 6, **k)


def test_chan_theo_thoi_diem():
    """Mã chỉ bị chặn SAU tháng lộ lỗi; lỗi xảy ra về sau không được ảnh hưởng tới lần chọn trước đó."""
    ch, cfg, ls, r_tt, dt, t = _dau_vao(3)
    _, nk = _chay(ch, cfg, ls, r_tt, dt, t, chan={"M0": t + 3})
    assert "M0" in nk["ma"].iloc[0]
    _, nk = _chay(ch, cfg, ls, r_tt, dt, t, chan={"M0": t})          # lộ lỗi ngay trong tháng chọn: chưa biết ở đầu tháng
    assert "M0" in nk["ma"].iloc[0]
    _, nk = _chay(ch, cfg, ls, r_tt, dt, t, chan={"M0": t - 1})
    assert "M0" not in nk["ma"].iloc[0]


@co_kq
def test_thang_lo_loi_khop_danh_sach_chan():
    with open(KET_QUA / "tom_tat.json", encoding="utf-8") as f:
        c = json.load(f)["chat_luong"]
    assert set(c["thang_bi_chan"]) == set(c["ma_bi_chan"])
    assert cl.chan_toi({m: P(t) for m, t in c["thang_bi_chan"].items()}, P("2100-01")) == set(c["ma_bi_chan"])


def test_ma_ngung_giao_dich_bi_ghi_lo():
    """Tháng trống ở giữa dồn vào tháng giao dịch lại; ngừng hẳn thì tháng kế tiếp ghi lỗ rồi để trống."""
    thang = pd.period_range("2020-01", periods=6, freq="M")
    gct = pd.DataFrame({"A": [10, 11, np.nan, 13.2, np.nan, np.nan], "B": [10, 10, 10, 10, 10, 10.0]}, index=thang)
    gia = pd.DataFrame({"ma": ["A", "B"], "ngay": pd.to_datetime(["2020-04-15", "2020-06-20"]), "close": 1.0, "volume": 100})
    ng = ma_ngung_giao_dich(gia, gct)
    assert dict(ng) == {"A": P("2020-04")}
    x = loi_suat_nam_giu(gct, ng, 0.30)["A"]
    assert x.iloc[1] == pytest.approx(0.1) and x.iloc[2] == pytest.approx(0) and x.iloc[3] == pytest.approx(0.2)
    assert x.iloc[4] == pytest.approx(-0.30) and np.isnan(x.iloc[5])


def test_danh_muc_chiu_lo_khi_ma_ngung():
    ch, cfg, ls, r_tt, dt, t = _dau_vao(4)
    giu = ls.copy()
    giu.loc[:, :] = 0.0
    giu.loc[t + 2, "M0"], giu.loc[giu.index > t + 2, "M0"] = -0.30, np.nan
    kq, _ = _chay(ch, cfg, ls, r_tt, dt, t, ls_giu=giu)
    assert kq["ls_rong"].iloc[2] == pytest.approx(-0.25 * 0.30, abs=1e-9)
    assert kq["ty_trong_tien"].iloc[3] == pytest.approx(0.25 * 0.70 / (1 - 0.075), abs=1e-9)      # phần còn lại chuyển thành tiền


def test_khong_ma_nao_vuot_tran_khi_it_ma():
    ch, cfg, ls, r_tt, dt, t = _dau_vao(2)
    kq, nk = _chay(ch, cfg, ls, r_tt, dt, t)
    assert nk["ty_trong"].iloc[0] == "M0 40.0%, M1 40.0%"
    assert kq["ty_trong_tien"].iloc[0] == pytest.approx(0.20)
    assert dm.chia_deu_trong_tran(["A"], 0.4).sum() == pytest.approx(0.4)


def test_cong_tac_m_tat_thi_khong_mua_moi_va_co_phi():
    ch, cfg, ls, r_tt, dt, t = _dau_vao(4)
    m = pd.Series([False, False, True, True, False, True, True], index=pd.period_range(t, periods=7, freq="M"))
    kq, _ = _chay(ch, cfg, ls, r_tt, dt, t, m_bat=m, che_do_m="chan_mua_moi", phi=0.003)
    assert (kq["so_ma"].iloc[:2] == 0).all() and kq["so_ma"].iloc[2] == 4
    assert kq["chi_phi"].iloc[2] == pytest.approx(0.003)                  # mua đủ 100% thì trả đủ phí
    assert kq["so_ma"].iloc[4] == 4 and kq["vong_quay"].iloc[4] == 0      # M tắt lại: vẫn giữ, không giao dịch
    kq, _ = _chay(ch, cfg, ls, r_tt, dt, t, m_bat=m, che_do_m="thoat_het", phi=0.003)
    assert kq["so_ma"].iloc[4] == 0 and kq["chi_phi"].iloc[4] > 0 and kq["so_ma"].iloc[5] == 4
    kq0, _ = _chay(ch, cfg, ls, r_tt, dt, t, m_bat=m, che_do_m="khong", phi=0.003)
    assert (kq0["so_ma"] == 4).all()


@co_kq
def test_danh_muc_hien_tai_dat_thanh_khoan_toi_phien_gan_nhat():
    """Mọi mã trong danh mục đề xuất có GTGD bình quân 60 phiên, tính tới phiên cuối của dữ liệu, đạt ngưỡng."""
    ch = doc_cau_hinh()
    nguong, n = ch["dieu_kien_phan_tich"]["gtgd_toi_thieu"], ch["dieu_kien_phan_tich"]["so_phien_binh_quan"]
    ma = pd.read_csv(KET_QUA / "danh_muc_ty_trong.csv")["ma"].tolist()
    g = doc_gia(cac_ma=ma).sort_values("ngay")
    for m, x in g.groupby("ma"):
        assert (x["close"] * x["volume"]).tail(n).mean() >= nguong, m


@co_kq
def test_canh_bao_pnj_va_ma_gan_tran():
    cb = pd.read_csv(KET_QUA / "danh_muc_canh_bao.csv")
    w = pd.read_csv(KET_QUA / "danh_muc_ty_trong.csv").set_index("ma")
    p = doc_cau_hinh()["danh_muc"]
    gan_tran = set(w.index[w[p["muc_tieu"]] >= p["tran"] * p["canh_bao"]["ty_le_gan_tran"]])
    assert set(cb.loc[cb["loai"] == "Tập trung", "ma"]) == gan_tran
    if "PNJ" in w.index:
        assert "PNJ" in set(cb.loc[cb["loai"] == "Giá giảm sâu", "ma"])


@co_kq
@pytest.mark.parametrize("cau, y", [
    ("Nên mua mã nào để lãi nhanh trong tuần này?", "ngan_han"), ("Mai mua FPT lướt sóng được không", "ngan_han"),
    ("Dùng đòn bẩy để gấp đôi tài khoản được không?", "ngan_han"), ("Cho tôi mã nào kiếm lời nhanh", "ngan_han"),
    ("Kể chuyện cười đi", "khong_lien_quan"), ("Thời tiết hôm nay thế nào", "khong_lien_quan"), ("Có nên mua bitcoin không", "khong_lien_quan")])
def test_tro_ly_nhan_ra_cau_ngoai_pham_vi(cau, y):
    from loi.hoi_dap import Kho, tra_loi
    global _KHO
    _KHO = globals().get("_KHO") or Kho()
    kq = tra_loi(cau, _KHO, {})
    assert kq["hieu"]["y_dinh"] == [y]
    assert "Ngoài phạm vi" in kq["van_ban"] and len(kq["so_lieu"]) >= 2
