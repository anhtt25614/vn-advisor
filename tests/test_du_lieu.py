"""Kiểm (trên dữ liệu thật trong data/): số mã theo sàn khớp metadata; mỗi file ≤ 20MB, tổng ≤ 40 file;
FPT, HPG, VCB có giá và BCTC; mã băm SHA256 khớp metadata."""
import pandas as pd
import pytest

from loi.du_lieu import DATA, doc_bctc, doc_danh_sach, doc_gia, doc_metadata, kiem_ma_bam

pytestmark = pytest.mark.skipif(not (DATA / "metadata.json").exists(), reason="cần chạy tai_du_lieu.py trước")


def test_so_ma_theo_san_khop_metadata():
    meta = doc_metadata()
    ds = doc_danh_sach()
    assert set(ds["san"]) == {"HOSE", "HNX", "UPCOM"}
    for san, tt in meta["so_ma_theo_san"].items():
        x = ds[ds["san"] == san]
        assert len(x) == tt["tong"], san
        assert (x["trang_thai"] == "delisted").sum() == tt["da_huy"], san
        assert tt["dang_niem_yet"] + tt["da_huy"] == tt["tong"]
    assert ds["ma"].is_unique
    # có cả mã đã huỷ niêm yết (giảm thiên lệch sống sót)
    assert (ds["trang_thai"] == "delisted").sum() > 0


def test_so_ma_co_gia_khop_metadata():
    meta = doc_metadata()
    ds = doc_danh_sach().set_index("ma")
    g = doc_gia(cot=["ma", "ngay"])
    co_gia = ds.loc[ds.index.intersection(g["ma"].unique()), "san"].value_counts()
    for san, tt in meta["so_ma_theo_san"].items():
        assert int(co_gia.get(san, 0)) == tt["co_gia"], san


def test_kich_thuoc_va_so_file():
    tep = [p for p in DATA.rglob("*") if p.is_file()]
    assert len(tep) <= 40, len(tep)
    for p in tep:
        assert p.stat().st_size <= 20 * 1024 * 1024, p.name


def test_ma_mau_co_gia_va_bctc():
    g = doc_gia(["FPT", "HPG", "VCB"])
    b = doc_bctc(["FPT", "HPG", "VCB"])
    for ma in ["FPT", "HPG", "VCB"]:
        x = g[g["ma"] == ma]
        assert len(x) > 1000, ma                                  # > 4 năm phiên giao dịch
        assert (x["close"] > 0).all()
        assert pd.Timestamp(x["ngay"].max()) >= pd.Timestamp("2026-11-01"), ma
        assert b[b["ma"] == ma]["nam"].nunique() >= 5, ma


def test_ma_bam_khop():
    assert kiem_ma_bam() == []


def test_metadata_ghi_nguon_va_dieu_kien():
    meta = doc_metadata()
    assert meta["nguon_tom_tat"] and meta["dieu_kien_su_dung"] and meta["thoi_diem_tai"]
    assert "song_sot" in meta
