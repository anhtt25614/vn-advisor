"""Kiểm F-Score doanh nghiệp giả 2 năm khớp tính tay; ngân hàng bị loại; đổi ngưỡng thì số mã đổi; giá trị nhập không bị cắt."""
import copy
import json

import numpy as np
import pandas as pd

from loi import loc
from loi.chi_so import loc_buffett, nam_bao_cao_kha_dung, them_lich_su, tinh_chi_so, tinh_fscore
from loi.du_lieu import doc_cau_hinh


def _ct(ma):
    # Năm 2017 chỉ để có tổng tài sản đầu năm cho 2018.
    return pd.DataFrame({
        "ma": ma, "nam": [2017, 2018, 2019],
        "tts": [1000.0, 1000.0, 1100.0], "lnst": [0, 50.0, 80.0], "lnst_me": [0, 50.0, 80.0],
        "vcsh": [500.0, 500.0, 560.0], "nci_trong_vcsh": 0.0, "cfo": [0, 60.0, 120.0],
        "vay_dh": [0, 200.0, 150.0], "tsnh": [0, 400.0, 500.0], "nnh": [0, 300.0, 300.0],
        "ln_gop": [0, 200.0, 260.0], "dt_thuan": [0, 1000.0, 1200.0], "npt": [500.0, 500.0, 540.0],
        "von_gop": [0, 1e9, 1.1e9]})


def test_fscore_tinh_tay():
    f = tinh_fscore(tinh_chi_so(_ct("ABC")), set(), set(), set(), 5).set_index("nam")
    # 2019: ROA 80/1000 > 0 (1); CFO/TA 0,12 > 0 (1); ΔROA 0,08 − 0,05 > 0 (1); CFO/TA 0,12 > ROA 0,08 (1);
    # đòn bẩy 150/1050 < 200/1000 (1); thanh toán 500/300 > 400/300 (1); vốn góp tăng: phát hành (0);
    # biên gộp 260/1200 > 200/1000 (1); vòng quay 1200/1000 > 1000/1000 (1)  => 8/9
    assert f.loc[2019, "diem"] == 8 and f.loc[2019, "so_tin_hieu"] == 9
    assert f.loc[2019, "f7_khong_phat_hanh"] == 0
    assert 2017 not in f.index


def test_tin_hieu_thieu_bi_loai_va_quy_doi():
    ct = _ct("ABC")
    ct["ln_gop"] = np.nan
    f = tinh_fscore(tinh_chi_so(ct), set(), set(), set(), 5).set_index("nam")
    assert f.loc[2019, "so_tin_hieu"] == 8 and f.loc[2019, "diem"] == 7
    assert abs(f.loc[2019, "ty_le"] - 7 / 8) < 1e-12


def test_ngan_hang_bi_loai():
    cs = tinh_chi_so(pd.concat([_ct("ABC"), _ct("VCB")]))
    f = tinh_fscore(cs, {"VCB"}, set(), set(), 5)
    assert "VCB" not in set(f["ma"]) and "ABC" in set(f["ma"])
    b = loc_buffett(them_lich_su(cs[~cs["ma"].isin({"VCB"})], 5),
                    {"roe_tb_toi_thieu": 0.15, "roe_nam_toi_thieu": 0.1, "no_tren_tai_san_toi_da": 0.5})
    assert "VCB" not in set(b["ma"])


def test_do_tre_cong_bo():
    assert nam_bao_cao_kha_dung(pd.Period("2020-04", "M"), 5) == 2018
    assert nam_bao_cao_kha_dung(pd.Period("2020-05", "M"), 5) == 2019
    assert nam_bao_cao_kha_dung(pd.Period("2021-03", "M"), 5) == 2019


def _bang_thang(n: int = 300, seed: int = 0) -> pd.DataFrame:
    """Bảng đặc trưng một tháng giả, đủ mọi cột trong sổ đăng ký."""
    rng = np.random.default_rng(seed)
    ch = doc_cau_hinh()
    b = pd.DataFrame({"ma": [f"M{i:03d}" for i in range(n)], "san": rng.choice(["HOSE", "HNX", "UPCOM"], n),
                      "gia_cuoi": 10000.0, "la_tai_chinh": rng.random(n) < 0.1, "so_thang_ls": rng.integers(10, 120, n).astype(float),
                      "gtgd_60": np.exp(rng.normal(np.log(2e9), 1.5, n)), "ten": "X", "nganh_cap1": "Y"})
    for c in loc.so_dang_ky(ch):
        if c["cot"] not in b:
            b[c["cot"]] = rng.normal(1, 1, n) * c["he_so"] * 10
    b["fscore_9"] = rng.integers(0, 10, n).astype(float)
    b.loc[b["la_tai_chinh"], ["fscore_9", "roe_tb5"]] = np.nan
    return b


def test_doi_nguong_doi_so_ma():
    ch = doc_cau_hinh()
    b = _bang_thang()
    cfg = loc.cau_hinh_mac_dinh(ch)
    a = loc.chay_bo_loc(b, ch, cfg, set())
    cfg2 = copy.deepcopy(cfg)
    cfg2["dieu_kien"]["gtgd_toi_thieu"] = 0.5e9        # hạ ngưỡng thanh khoản -> nhiều mã đủ điều kiện hơn
    c = loc.chay_bo_loc(b, ch, cfg2, set())
    assert c["bang"]["du_dieu_kien"].sum() > a["bang"]["du_dieu_kien"].sum()
    cfg3 = copy.deepcopy(cfg)
    cfg3["chi_so"]["fscore"]["gia_tri"] = 8             # nâng ngưỡng F-Score -> ít mã đạt hơn
    d = loc.chay_bo_loc(b, ch, cfg3, set())
    assert d["bang"]["dat_tat_ca"].sum() < a["bang"]["dat_tat_ca"].sum()
    assert len(a["top"]) <= cfg["so_ma"]
    # các tầng giảm dần, phễu giảm dần
    t = a["tang"]["so_ma"].tolist()[:6]
    assert all(x >= y for x, y in zip(t, t[1:]))
    p = a["pheu"]["so_ma_con_lai"].tolist()
    assert all(x >= y for x, y in zip(p, p[1:]))


def test_gia_tri_nhap_khong_bi_cat():
    ch = doc_cau_hinh()
    cfg = loc.cau_hinh_mac_dinh(ch)
    cfg["chi_so"]["roe_tb5"]["gia_tri"] = -999.0
    cfg["chi_so"]["fscore"]["gia_tri"] = 12.5
    cfg2 = loc.tu_json(json.dumps(cfg), ch)                 # lưu rồi nạp lại JSON: giữ nguyên
    assert cfg2["chi_so"]["roe_tb5"]["gia_tri"] == -999.0 and cfg2["chi_so"]["fscore"]["gia_tri"] == 12.5
    cb = loc.canh_bao_gia_tri(ch, cfg2)
    assert any("F-Score" in x for x in cb) and any("bất thường" in x for x in cb)
    kq = loc.chay_bo_loc(_bang_thang(), ch, cfg2, set())
    assert kq["bang"]["dat_tat_ca"].sum() == 0              # F-Score ≥ 12,5/9: không mã nào đạt, không bị cắt về 9
    assert loc.ma_bam_cau_hinh(cfg2) != loc.ma_bam_cau_hinh(loc.cau_hinh_mac_dinh(ch))


def test_bo_dem_cau_hinh():
    ch = doc_cau_hinh()
    da = set()
    cfg = loc.cau_hinh_mac_dinh(ch)
    assert loc.bo_dem_cau_hinh(da, cfg) == 1 and loc.bo_dem_cau_hinh(da, cfg) == 1
    cfg["so_ma"] = 7
    assert loc.bo_dem_cau_hinh(da, cfg) == 2
