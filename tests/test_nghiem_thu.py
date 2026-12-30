"""Kiểm (6 bài, trên dữ liệu thật trong data/ và kết quả trong ket_qua/): 1) không nhìn trước; 2) thị trường giảm mạnh 3/2020 thì công tắc M tắt; 3) độ trễ công bố BCTC;
4) ràng buộc danh mục; 5) đầu ra đủ tệp đủ cột; 6) đổi tham số thì kết quả đổi."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from loi import chi_so as cs
from loi import danh_muc as dm
from loi import khuyen_nghi as kn
from loi import kiem_thu as kt
from loi import loc
from loi.du_lieu import KET_QUA, doc_cau_hinh, doc_chi_so, doc_gia, doc_loi_suat_thang, gia_cuoi_thang, loi_suat_chi_so, loi_suat_don

pytestmark = pytest.mark.skipif(not (KET_QUA / "tom_tat.json").exists(), reason="cần chạy chay_pipeline.py trước")


@pytest.fixture(scope="module")
def du():
    """Dữ liệu thật đã qua pipeline: bảng đặc trưng theo tháng, lợi suất tháng, VN-Index, mã bị chặn."""
    ch = doc_cau_hinh()
    dai = pd.read_parquet(KET_QUA / "dac_trung_thang.parquet")
    dai["thang"] = pd.PeriodIndex(dai["thang"], freq="M")
    ls = doc_loi_suat_thang()
    r_tt = ls.pop("VNINDEX")
    ls = ls.drop(columns=["HNXINDEX"], errors="ignore")
    with open(KET_QUA / "tom_tat.json", encoding="utf-8") as f:
        tt = json.load(f)
    return {"ch": ch, "dai": dai, "theo_thang": {t: g.reset_index(drop=True) for t, g in dai.groupby("thang")},
            "ls": ls, "r_tt": r_tt, "chan": set(tt["chat_luong"]["ma_bi_chan"]), "chi_so": doc_chi_so(), "tt": tt}


def _cfg_kt(ch):
    cfg = loc.cau_hinh_mac_dinh(ch)
    cfg["dieu_kien"]["so_thang_toi_thieu"] = ch["kiem_thu"]["so_thang_toi_thieu"]
    return cfg


def test_1_khong_nhin_truoc(du):
    ch = du["ch"]
    # (a) bảng đặc trưng: tính lại chỉ với giá tới 30/6/2021 thì mọi dòng tới tháng 7/2021 không đổi
    ma = ["FPT", "HPG", "VNM", "MWG", "PNJ", "SAB"]
    gia = doc_gia(ma)
    csn = pd.read_csv(KET_QUA / "chi_so_nam.csv", usecols=["ma", "nam", "roe", "fscore_9"])
    csn = csn[csn["ma"].isin(ma)]
    vni = doc_chi_so()

    def bang(g):
        n = g["ngay"].max()
        ls = loi_suat_don(gia_cuoi_thang(g, n))
        r = loi_suat_chi_so(vni[vni["ngay"] <= n], "VNINDEX", n).reindex(ls.index)
        gt = cs.dac_trung_gia_ngay(g, ch["ky_thuat"], 60, 30)
        return cs.bang_dac_trung(ls, r, gt, csn, ch["rf"]["nam"] / 12, 5, 36, 24)

    day_du = bang(gia)
    cat = bang(gia[gia["ngay"] <= pd.Timestamp("2021-06-30")])
    t = pd.Period("2021-07", "M")
    cot = [c for c in cat.columns if c not in ("thang", "ma")]
    a = day_du[day_du["thang"] <= t].set_index(["thang", "ma"])[cot].sort_index()
    b = cat[cat["thang"] <= t].set_index(["thang", "ma"])[cot].sort_index()
    pd.testing.assert_frame_equal(a, b)
    # (b) kiểm thử walk-forward: đổi lợi suất sau tháng t thì kết quả tới t không đổi
    t = pd.Period("2021-06", "M")
    tham = (du["r_tt"], ch, _cfg_kt(ch), ch["danh_muc"], "Chia đều", ch["kiem_thu"]["phi"], du["chan"],
            pd.Period("2018-05", "M"), pd.Period("2023-12", "M"))
    k1, _ = kt.mo_phong(du["theo_thang"], du["ls"], *tham)
    ls2 = du["ls"].copy()
    ls2.loc[t + 1:] = ls2.loc[t + 1:] * -2 + 0.3
    k2, _ = kt.mo_phong(du["theo_thang"], ls2, *tham)
    pd.testing.assert_frame_equal(k1.loc[:t], k2.loc[:t])
    assert not k1.loc[t + 1:].equals(k2.loc[t + 1:])


def test_2_cong_tac_m_tat_sau_thang_3_2020(du):
    ch = du["ch"]
    m = kn.cong_tac_m(du["chi_so"], pd.Period("2020-04", "M"), ch["khuyen_nghi"]["ma_thang_cong_tac"])
    assert m["thang_du_lieu"] == "2020-03" and m["bat"] is False and m["vnindex"] < m["ma"]
    b, _ = kn.khuyen_nghi_thang(du["theo_thang"][pd.Period("2020-04", "M")], du["chi_so"], du["r_tt"],
                                pd.Period("2020-04", "M"), ch, ch["dieu_kien_phan_tich"]["gtgd_toi_thieu"])
    assert (b["khuyen_nghi"] == "Mua").sum() == 0 and (b["dk6_cong_tac_m"] == False).all()  # noqa: E712


def test_3_do_tre_cong_bo(du):
    dai = du["dai"]
    nam = dai.groupby("thang")["nam_bctc"].agg(["min", "max"])
    for t, n in [("2020-03", 2018), ("2020-04", 2018), ("2020-05", 2019), ("2021-04", 2019), ("2021-05", 2020)]:
        assert tuple(nam.loc[pd.Period(t, "M")]) == (n, n), t
    csn = pd.read_csv(KET_QUA / "chi_so_nam.csv", usecols=["ma", "nam", "roe"]).set_index(["ma", "nam"])["roe"]
    x = dai[(dai["ma"] == "FPT")].set_index("thang")["roe"]
    assert abs(x.loc[pd.Period("2020-04", "M")] - csn.loc[("FPT", 2018)]) < 1e-6
    assert abs(x.loc[pd.Period("2020-05", "M")] - csn.loc[("FPT", 2019)]) < 1e-6
    nk = pd.read_csv(KET_QUA / "kiem_thu_nhat_ky.csv")
    assert set(nk["thang"].astype(str).str[5:7]) == {"05"}          # chỉ tái cân bằng tháng 5


def test_4_rang_buoc_danh_muc(du):
    p = du["ch"]["danh_muc"]
    w = pd.read_csv(KET_QUA / "danh_muc_ty_trong.csv").set_index("ma")
    assert ((w.sum() - 1).abs() < 1e-6).all()
    assert (w >= p["san"] - 1e-6).all().all() and (w <= p["tran"] + 1e-6).all().all()
    assert p["san"] * len(w) <= 1 <= p["tran"] * len(w)
    lenh = pd.read_csv(KET_QUA / "lenh_mua_lo100.csv")
    assert (lenh["so_cp"] % p["lo"] == 0).all()
    tong = lenh.groupby("phuong_an")["gia_tri"].sum() + lenh.groupby("phuong_an")["tien_mat_con_lai"].first()
    assert (lenh.groupby("phuong_an")["gia_tri"].sum() <= p["von_dau_tu"]).all()
    assert np.allclose(tong, p["von_dau_tu"])
    gt = pd.read_csv(KET_QUA / "danh_muc_giai_thich.csv")
    assert abs(gt["dong_gop_rui_ro"].sum() - 1) < 1e-6


CAN_CO = {
    "chat_luong.csv": ["kiem_tra", "so_loi", "muc_do", "quyet_dinh", "anh_huong"],
    "tang_du_dieu_kien.csv": ["tang", "so_ma"], "pheu_loc.csv": ["buoc", "so_ma_con_lai"],
    "loc_hien_tai.csv": ["ma", "san", "du_dieu_kien", "ly_do_loai", "dat_tat_ca", "diem_xep_hang"],
    "rui_ro_sinh_loi.csv": ["ma", "do_lech_nam", "var95_lich_su", "var95_tham_so", "sut_giam_toi_da"],
    "kiem_dinh_phi_tuyen.csv": ["ma", "p_reset"],
    "capm.csv": ["ma", "alpha_nam", "beta", "p_alpha", "p_alpha_bh", "r2", "durbin_watson", "p_jarque_bera", "p_breusch_pagan"],
    "capm_60_thang.csv": ["ma", "beta"], "capm_do_nhay_rf.csv": ["rf_nam"], "fcff_do_nhay_minh_hoa.csv": ["g_dai_han"],
    "chi_so_nam.csv": ["ma", "nam", "fscore_9", "roe_tb5", "dat_buffett"],
    "kiem_chung_fscore.csv": ["nam", "so_qs", "spearman"], "kiem_chung_fscore_nhom.csv": ["nam", "so_qs", "ls_tb"],
    "danh_muc_ty_trong.csv": ["ma", "Chia đều", "Rủi ro thấp nhất", "Sharpe cao nhất"],
    "danh_muc_hieu_suat.csv": ["phuong_an", "loi_suat", "do_lech", "sharpe", "so_ma_hieu_dung", "ty_so_da_dang_hoa"],
    "danh_muc_giai_thich.csv": ["ma", "dong_gop_rui_ro", "sharpe_can_bien", "rang_buoc_cham"],
    "duong_bien.csv": ["loi_suat", "do_lech"], "danh_muc_bootstrap.csv": [],
    "lenh_mua_lo100.csv": ["ma", "so_cp", "gia", "ngay_gia", "tien_mat_con_lai", "phuong_an"],
    "kiem_thu_hieu_qua.csv": ["pha", "chien_luoc", "cagr", "do_lech_nam", "sharpe", "sut_giam_lon_nhat", "vong_quay_nam", "alpha_nam",
                              "t_nw_vuot_troi"],
    "kiem_thu_loi_suat_thang.csv": ["thang", "VN-Index", "Cấu hình hiện tại"], "kiem_thu_theo_nam.csv": ["nam"],
    "kiem_thu_ablation.csv": ["chien_luoc", "cagr_tang_them"], "kiem_thu_sai_lech.csv": ["sai_lech", "trang_thai"],
    "kiem_thu_do_nhay_phi.csv": ["phi", "cagr"], "kiem_thu_suy_giam.csv": ["chien_luoc", "pha", "suy_giam"],
    "du_bao_do_sau.csv": ["do_sau", "rmse_train", "rmse_test"], "du_bao_ic_thang.csv": ["thang", "ic_rf"],
    "khuyen_nghi.csv": ["ma", "khuyen_nghi", "ly_do", "dk1_thanh_khoan", "dk6_cong_tac_m", "canh_bao"],
    "kiem_chung_robot_nhom.csv": ["nam", "khuyen_nghi", "so_qs", "ls_tb"],
}


def test_5_dau_ra_du_tep_du_cot():
    with open(KET_QUA / "danh_sach_tep.json", encoding="utf-8") as f:
        da_ghi = set(json.load(f))
    for ten, cot in CAN_CO.items():
        assert ten in da_ghi, ten
        d = pd.read_csv(KET_QUA / ten, nrows=5)
        assert set(cot) <= set(d.columns), (ten, set(cot) - set(d.columns))
        assert len(d) > 0, ten
    for ten in ["tom_tat.json", "du_bao.json", "cong_tac_m.json", "fcff_fcfe_minh_hoa.json", "ket_qua_goc.json"]:
        assert ten in da_ghi
        with open(KET_QUA / ten, encoding="utf-8") as f:
            assert json.load(f)
    for ten in da_ghi:
        assert (KET_QUA / ten).exists(), ten
    # không NaN ở các cột trọng yếu
    assert not pd.read_csv(KET_QUA / "danh_muc_ty_trong.csv").isna().any().any()
    assert not pd.read_csv(KET_QUA / "kiem_thu_hieu_qua.csv")[["cagr", "sharpe"]].isna().any().any()


def test_6_doi_tham_so_ket_qua_doi(du):
    ch = du["ch"]
    bang = du["theo_thang"][max(du["theo_thang"])]
    cfg = loc.cau_hinh_mac_dinh(ch)
    a = loc.chay_bo_loc(bang, ch, cfg, du["chan"])
    c2 = copy.deepcopy(cfg)
    c2["dieu_kien"]["gtgd_toi_thieu"] = 5e9
    b = loc.chay_bo_loc(bang, ch, c2, du["chan"])
    assert b["bang"]["du_dieu_kien"].sum() < a["bang"]["du_dieu_kien"].sum()
    c3 = copy.deepcopy(cfg)
    c3["chi_so"]["fscore"]["gia_tri"] = 7
    assert loc.chay_bo_loc(bang, ch, c3, du["chan"])["bang"]["dat_tat_ca"].sum() < a["bang"]["dat_tat_ca"].sum()
    # khớp với kết quả pipeline đã lưu
    assert int(a["bang"]["dat_tat_ca"].sum()) == du["tt"]["loc"]["so_dat"]
    assert a["top"]["ma"].tolist() == du["tt"]["loc"]["top"]
    # đổi trần tỷ trọng thì tỷ trọng đổi
    p = dict(ch["danh_muc"])
    top = a["top"]["ma"].tolist()
    w1 = dm.xay_danh_muc(du["ls"][top], du["r_tt"], ch["rf"]["nam"], p)["ty_trong"]["Sharpe cao nhất"]
    w2 = dm.xay_danh_muc(du["ls"][top], du["r_tt"], ch["rf"]["nam"], dict(p, tran=0.2))["ty_trong"]["Sharpe cao nhất"]
    assert w2.max() <= 0.2 + 1e-6 and not np.allclose(w1.values, w2.values)
