"""Kiểm nạp được thư viện; cấu hình hợp lệ."""
import importlib

import pytest

from loi.du_lieu import doc_cau_hinh

THU_VIEN = ["pandas", "numpy", "scipy", "statsmodels", "sklearn", "plotly", "streamlit", "pyarrow", "yaml",
            "nbformat", "nbclient", "openpyxl"]


@pytest.mark.parametrize("ten", THU_VIEN)
def test_import_thu_vien(ten):
    importlib.import_module(ten)


@pytest.mark.xfail(reason="vnstock không cài được vào .venv (không có trên PyPI cho Python hiện tại). Dự án gọi trực tiếp các API công khai "
                          "mà vnstock dùng (VNDirect, KBS, Vietcap).", strict=False)
def test_import_vnstock():
    importlib.import_module("vnstock")


def test_cau_hinh_hop_le():
    ch = doc_cau_hinh()
    dm = ch["danh_muc"]
    assert dm["san"] * dm["so_ma"] <= 1 <= dm["tran"] * dm["so_ma"]
    assert 0 < ch["rf"]["nam"] < 0.2 and "GIẢ ĐỊNH" in ch["rf"]["nhan"]
    assert ch["kiem_thu"]["phi"] == 0.003 and ch["kiem_thu"]["phi_do_nhay"] == [0.001, 0.005]
    assert ch["giai_doan"]["moc_cat"] == "2020-12-31"
