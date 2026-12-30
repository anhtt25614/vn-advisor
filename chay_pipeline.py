"""PIPELINE VN-ADVISOR: chạy toàn bộ tính toán nặng (ngoài web), ghi kết quả vào ket_qua/.

Cách chạy:  .venv\\Scripts\\python.exe chay_pipeline.py          (khoảng vài phút)
Thứ tự (theo 7 bước phương pháp):
  (1) dữ liệu & chất lượng → bảng đặc trưng theo thời điểm → (2) phân tích từng mã (cơ bản, CAPM, FCFF/FCFE MINH HOẠ,
  F-Score, Buffett, kiểm chứng) → (3)(4) sàng lọc & xếp hạng → (5) danh mục tối ưu → (6) kiểm thử walk-forward
  → predict → (7) robot khuyến nghị & lệnh mua. Web, notebook và pipeline gọi CÙNG các hàm trong loi/.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Chạy được cả ở thư mục gốc lẫn trong quy_trinh/ (bản nộp): thêm thư mục chứa loi/ vào đường dẫn import
for _thu_muc in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (_thu_muc / "loi").is_dir():
        sys.path.insert(0, str(_thu_muc))
        break

from loi import chat_luong as cl  # noqa: E402
from loi import chi_so as cs
from loi import danh_muc as dm
from loi import du_bao as db
from loi import khuyen_nghi as kn
from loi import kiem_thu as kt
from loi import loc
from loi.du_lieu import (DATA, KET_QUA, doc_bctc, doc_cau_hinh, doc_chi_so, doc_danh_sach, doc_gia, doc_metadata, gia_cuoi_thang,
                         loi_suat_chi_so, loi_suat_don, loi_suat_log, loi_suat_nam_giu, ma_bam_dict, ma_ngung_giao_dich)

COT_CS_NAM = ["ma", "nam", "roa", "d_roa", "roe", "roe_tb5", "roe_min5", "no_tren_ts", "sigma_roa", "sigma_roa_trung_vi_nam",
              "sigma_roa_phan_vi", "roa_tren_sigma", "tang_truong_dt", "fscore_ty_le", "fscore_9", "so_tin_hieu",
              "so_tieu_chi_dat", "dat_buffett", "b1_roe_tb5", "b2_roe_min", "b3_no_ts", "b4_sigma_roa"]


# ------------------------------------------------------------------ ghi file
def lam_sach_json(o):
    """Đổi khoá thành chuỗi, số numpy thành số Python, NaN thành None (đệ quy)."""
    if isinstance(o, dict):
        return {(" | ".join(map(str, k)) if isinstance(k, tuple) else str(k)): lam_sach_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [lam_sach_json(v) for v in o]
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if o is None or isinstance(o, (str, int)):
        return o
    return str(o)


DA_GHI: set[str] = set()   # tên tệp pipeline đã ghi vào ket_qua/ (danh mục tệp dùng khi đóng gói)


def ghi(df: pd.DataFrame, ten: str, thu_muc: Path | None = None) -> None:
    """Ghi bảng vào ket_qua/ (csv UTF-8 hoặc parquet theo đuôi tên)."""
    p = (thu_muc or KET_QUA) / ten
    if thu_muc is None:
        DA_GHI.add(ten)
    if p.suffix == ".parquet":
        df.to_parquet(p, index=False, compression="zstd")
    else:
        df.to_csv(p, index=False, encoding="utf-8")


def ghi_json(obj: dict, ten: str) -> None:
    """Ghi json UTF-8 vào ket_qua/."""
    DA_GHI.add(ten)
    with open(KET_QUA / ten, "w", encoding="utf-8") as f:
        json.dump(lam_sach_json(obj), f, ensure_ascii=False, indent=2)


def thang_str(df: pd.DataFrame) -> pd.DataFrame:
    """Index Period -> cột chuỗi 'thang' YYYY-MM."""
    d = df.copy()
    d.index = d.index.astype(str)
    d.index.name = "thang"
    return d.reset_index()


class PhienChay:
    """Giữ dữ liệu dùng chung giữa các bước của pipeline."""

    def __init__(self, ch: dict):
        self.ch = ch
        self.tt: dict = {}            # tóm tắt cho web/chatbot/tài liệu
        self.t0 = time.time()
        self.rf = ch["rf"]["nam"]
        self.rf_t = self.rf / 12
        self.moc_cat = pd.Period(ch["giai_doan"]["moc_cat"], "M")
        self.luc_chay = time.strftime("%Y-%m-%d %H:%M:%S")
        self.ma_bam = ma_bam_dict({k: v for k, v in ch.items() if k != "du_an"})   # phần tham số, không gồm lời văn
        self.nhat_ky = [f"Bắt đầu {self.luc_chay}; mã băm tham số {self.ma_bam}"]

    def log(self, s: str) -> None:
        """In tiến trình kèm thời gian, đồng thời giữ lại để ghi nhật ký chạy."""
        self.nhat_ky.append(f"[{time.time() - self.t0:6.1f}s] {s}")
        print(self.nhat_ky[-1], flush=True)

    def ghi_nhat_ky(self) -> None:
        """Ghi ket_qua/nhat_ky_chay.txt (lần chạy gần nhất): thời điểm, mã băm tham số, từng bước, lỗi nếu có."""
        DA_GHI.add("nhat_ky_chay.txt")
        with open(KET_QUA / "nhat_ky_chay.txt", "w", encoding="utf-8") as f_:
            f_.write("\n".join(self.nhat_ky) + "\n")

    # ============================================================ (1) dữ liệu & chất lượng
    def doc_du_lieu(self) -> None:
        self.meta = doc_metadata()
        self.ds = doc_danh_sach()
        self.gia = doc_gia(cot=["ma", "ngay", "open", "high", "low", "close", "volume"])
        self.gia = self.gia[self.gia["ma"].isin(self.ds["ma"])]
        self.chi_so = doc_chi_so()
        self.bctc = doc_bctc()
        self.ngay_cuoi = self.gia["ngay"].max()
        self.tt["dong_chay"] = [{"buoc": "Danh sách mã (HOSE, HNX, UPCoM, gồm đã huỷ niêm yết)", "so_ma": int(len(self.ds)), "so_dong": int(len(self.ds))},
                                {"buoc": "Giá ngày đã tải", "so_ma": int(self.gia["ma"].nunique()), "so_dong": int(len(self.gia))},
                                {"buoc": "BCTC năm đã tải (dòng chỉ tiêu)", "so_ma": int(self.bctc["ma"].nunique()), "so_dong": int(len(self.bctc))}]
        self.log(f"Đọc: {len(self.ds)} mã, {self.gia['ma'].nunique()} mã có giá ({len(self.gia):,} dòng), "
                 f"{self.bctc['ma'].nunique()} mã có BCTC ({len(self.bctc):,} dòng)")

    def kiem_tra_chat_luong(self) -> None:
        cq, ch = self.ch["chat_luong"], self.ch
        rows = []
        r, chan_lap = cl.kt_dong_lap(self.gia, ["ma", "ngay"], "Giá"); rows.append(r)
        rows.append(cl.kt_o_trong(self.gia, ["open", "high", "low", "close", "volume"], "Giá"))
        r, chan_gia = cl.kt_gia_khong_hop_le(self.gia); rows.append(r)
        r, self.nhay_gia = cl.kt_nhay_gia(self.gia, cq["nguong_gia_ngay"]); rows.append(r)
        self.gct = gia_cuoi_thang(self.gia, self.ngay_cuoi)
        ls = loi_suat_don(self.gct)
        r, chan_ls = cl.kt_ls_thang(ls, cq["nguong_ls_thang"], self.nhay_gia); rows += r
        r, self.ty_le_thang_0 = cl.kt_thang_0(ls, cq["nguong_ty_le_thang_0"]); rows.append(r)
        khoa = ["ma", "nam", "mo_hinh", "ma_chi_tieu"]
        r, _ = cl.kt_dong_lap(self.bctc, khoa, "BCTC")
        lap = self.bctc[self.bctc.duplicated(khoa, keep=False)]
        chan_lap_bctc = set(zip(lap["ma"], lap["nam"]))
        if len(lap):
            r.update({"chi_tiet": "; ".join(f"{m}-{n}" for m, n in sorted(chan_lap_bctc)[:40]),
                      "quyet_dinh": "Bỏ toàn bộ (mã, năm) có hai bộ số (thường do đổi kỳ kế toán); không tự chọn bộ nào",
                      "anh_huong": "Mã thiếu năm đó trong F-Score/Buffett"})
        rows.append(r)
        bctc_sach = self.bctc[[(m, n) not in chan_lap_bctc for m, n in zip(self.bctc["ma"], self.bctc["nam"])]]
        phi_tc = set(self.ds.loc[~self.ds["la_tai_chinh"], "ma"])
        self.ct = cs.bang_chi_tieu(bctc_sach)
        self.ct = self.ct[self.ct["ma"].isin(phi_tc)]
        then_chot = ["tts", "npt", "vcsh", "dt_thuan", "ln_gop", "lnst", "cfo", "tsnh", "nnh", "von_gop"]
        r, self.phu_chi_tieu = cl.kt_chi_tieu_thieu(self.ct[self.ct["nam"] >= 2014], then_chot); rows.append(r)
        r_cfo, chan_cfo = cl.kt_dong_tien(self.ct, cq["sai_so_luu_chuyen"]); rows += r_cfo
        r, chan_cd = cl.kt_can_doi(self.ct, cq["sai_so_can_doi"]); rows.append(r)
        r, self.ma_du_5_nam = cl.kt_du_nam(self.ct, ch["dieu_kien_phan_tich"]["so_nam_bctc_toi_thieu"], 2014); rows.append(r)
        self.chi_so_tc = cs.tinh_chi_so(self.ct, ch["fscore"]["menh_gia"])
        r, self.nam_bo_bien_gop = cl.kt_bien_gop_trung(self.chi_so_tc); rows.append(r)
        tc = self.ds["la_tai_chinh"]
        rows.append({"nhom": "BCTC", "kiem_tra": "Doanh nghiệp tài chính (ngân hàng, chứng khoán, bảo hiểm)", "so_kiem": len(self.ds),
                     "so_loi": int(tc.sum()), "so_ma": int(tc.sum()), "muc_do": "THÔNG TIN",
                     "ma_lien_quan": ", ".join(self.ds.loc[tc, "ma"].head(40)), "chi_tiet": "",
                     "quyet_dinh": "Loại khỏi F-Score/Buffett (cấu trúc BCTC khác); vẫn dùng cho CAPM, danh mục, kỹ thuật",
                     "anh_huong": "Không chấm F-Score/Buffett cho các mã này"})
        self.chat_luong = pd.DataFrame(rows)
        self.ma_chan = chan_lap | chan_gia | chan_ls          # mã đã lộ lỗi tới hôm nay: dùng cho bộ lọc hiện tại
        self.thang_chan = cl.thang_lo_loi(self.gia, ls, cq["nguong_ls_thang"], self.nhay_gia)   # dùng cho mọi phép kiểm quá khứ
        assert set(self.thang_chan) == self.ma_chan
        self.ma_nam_chan = chan_cfo | chan_cd
        ghi(self.chat_luong, "chat_luong.csv", DATA)
        ghi(self.chat_luong, "chat_luong.csv")
        ghi(self.nhay_gia.assign(ngay=self.nhay_gia["ngay"].dt.strftime("%Y-%m-%d")), "nhay_gia_ngay.csv")
        self.ls = ls
        self.ngung = ma_ngung_giao_dich(self.gia, self.gct)
        self.ls_giu = loi_suat_nam_giu(self.gct, self.ngung, ch["kiem_thu"]["ty_le_mat_khi_huy"])
        ghi(thang_str(self.ls_giu.astype("float32")), "loi_suat_nam_giu.parquet")
        ghi(self.ngung.astype(str).rename("thang_cuoi_giao_dich").rename_axis("ma").reset_index()
            .merge(self.ds[["ma", "san", "trang_thai"]], on="ma", how="left"), "ma_ngung_giao_dich.csv")
        self.ls_log = loi_suat_log(self.gct)
        self.r_tt = loi_suat_chi_so(self.chi_so, "VNINDEX", self.ngay_cuoi).reindex(self.ls.index)
        r_hnx = loi_suat_chi_so(self.chi_so, "HNXINDEX", self.ngay_cuoi).reindex(self.ls.index)
        ghi(thang_str(self.ls.astype("float32").assign(VNINDEX=self.r_tt, HNXINDEX=r_hnx)), "loi_suat_thang.parquet")
        ghi(thang_str(self.ls_log.astype("float32")), "loi_suat_thang_log.parquet")
        gia_sach = int((~self.gia["ma"].isin(self.ma_chan)).sum())
        self.tt["dong_chay"] += [
            {"buoc": "Sau kiểm tra chất lượng giá (bỏ mã bị chặn)", "so_ma": int(self.gia["ma"].nunique() - len(self.ma_chan)), "so_dong": gia_sach},
            {"buoc": "Lợi suất tháng (tháng × mã có ≥ 1 tháng)", "so_ma": int(self.ls.notna().any().sum()), "so_dong": int(self.ls.notna().sum().sum())},
            {"buoc": "BCTC phi tài chính sau khi bỏ (mã, năm) lỗi", "so_ma": int(self.ct["ma"].nunique()),
             "so_dong": int(len(self.ct) - sum(1 for m, n in zip(self.ct["ma"], self.ct["nam"]) if (m, n) in self.ma_nam_chan))}]
        self.tt["so_ma"] = self.dem_so_ma()
        self.tt["chat_luong"] = {"so_ma_bi_chan": len(self.ma_chan), "ma_bi_chan": sorted(self.ma_chan),
                                 "thang_bi_chan": {m: str(t) for m, t in sorted(self.thang_chan.items())},
                                 "so_ma_ngung_giao_dich": int(len(self.ngung)),
                                 "so_ma_nam_bctc_bi_loai": len(self.ma_nam_chan), "ty_le_cfo_am": float((self.ct["cfo"] < 0).mean()),
                                 "so_ma_tai_chinh": int(tc.sum()), "so_kiem_tra": int(len(self.chat_luong)),
                                 "so_loi_nang": int((self.chat_luong["muc_do"] == "NẶNG").sum())}
        self.log(f"Chất lượng: chặn {len(self.ma_chan)} mã, loại {len(self.ma_nam_chan)} (mã, năm) BCTC; "
                 f"{self.ls.shape[0]} tháng {self.ls.index.min()}→{self.ls.index.max()}")

    def dem_so_ma(self) -> dict:
        """Một cách đếm duy nhất cho số mã ở đầu quy trình; web và tài liệu đều đọc từ đây."""
        co_gia, co_ls = set(self.gia["ma"]), set(self.ls.columns)
        thieu = sorted(co_gia - co_ls)
        kq = {"danh_sach": int(len(self.ds)), "dang_niem_yet": int((self.ds["trang_thai"] == "listed").sum()),
              "da_huy": int((self.ds["trang_thai"] != "listed").sum()), "co_gia": len(co_gia),
              "da_huy_co_gia": int(self.ds.loc[self.ds["trang_thai"] != "listed", "ma"].isin(co_gia).sum()),
              "vao_pheu": len(co_ls), "co_gia_nhung_khong_vao_pheu": thieu}
        ghi(pd.DataFrame([
            ("Danh sách cổ phiếu ban đầu trên HOSE, HNX, UPCoM", kq["danh_sach"], f"gồm {kq['da_huy']} mã đã huỷ niêm yết"),
            ("Nguồn có giá ngày từ 1/2016", kq["co_gia"], f"{kq['danh_sach'] - kq['co_gia']} mã đã huỷ niêm yết, nguồn không còn giá"),
            ("Có phiên khớp lệnh trong tháng trọn vẹn, vào phễu lọc", kq["vao_pheu"],
             f"{len(thieu)} mã chỉ có giá tham chiếu, không có khối lượng khớp")], columns=["tang", "so_ma", "ghi_chu"]), "doi_chieu_so_ma.csv")
        return kq

    # ============================================================ (2) F-Score, Buffett theo năm
    def chi_so_nam(self) -> None:
        ch = self.ch
        loai_tc = set(self.ds.loc[self.ds["la_tai_chinh"], "ma"])
        self.fs = cs.tinh_fscore(self.chi_so_tc, loai_tc, self.ma_nam_chan, self.nam_bo_bien_gop, ch["fscore"]["so_tin_hieu_toi_thieu"])
        sach = self.chi_so_tc[[(m, n) not in self.ma_nam_chan for m, n in zip(self.chi_so_tc["ma"], self.chi_so_tc["nam"])]]
        lich = cs.loc_buffett(cs.them_lich_su(sach, ch["buffett"]["so_nam"]), ch["buffett"])
        f = self.fs[["ma", "nam", "ty_le", "diem_quy_doi_9", "so_tin_hieu", "diem"] + list(cs.TIN_HIEU)].rename(
            columns={"ty_le": "fscore_ty_le", "diem_quy_doi_9": "fscore_9"})
        self.cs_nam = lich.merge(f, on=["ma", "nam"], how="left")
        self.cs_nam["dat_buffett"] = self.cs_nam["dat_buffett"].astype(float).where(self.cs_nam["roe_tb5"].notna())  # chưa đủ 5 năm: không chấm
        self.cs_nam["dat_mo_rong"] = cs.loc_mo_rong(self.cs_nam, ch["mo_rong"])
        ghi(self.cs_nam[self.cs_nam["nam"] >= 2014], "chi_so_nam.csv")
        self.tt["fscore"] = {"so_quan_sat": int(len(self.fs)), "nam": [int(self.fs["nam"].min()), int(self.fs["nam"].max())],
                             "phan_bo_so_tin_hieu": self.fs["so_tin_hieu"].value_counts().sort_index().to_dict()}
        self.log(f"F-Score: {len(self.fs)} (mã, năm); Buffett chấm được {int(self.cs_nam['roe_tb5'].notna().sum())} (mã, năm)")

    # ============================================================ bảng đặc trưng theo thời điểm
    def dac_trung(self) -> None:
        ch = self.ch
        gia_thang = cs.dac_trung_gia_ngay(self.gia, ch["ky_thuat"], ch["dieu_kien_phan_tich"]["so_phien_binh_quan"],
                                          ch["dieu_kien_phan_tich"]["so_ngay_ngung_giao_dich"])
        dai = cs.bang_dac_trung(self.ls, self.r_tt, gia_thang, self.cs_nam[COT_CS_NAM], self.rf_t, ch["fscore"]["thang_cong_bo"],
                                ch["co_ban"]["cua_so_cuon_thang"], ch["co_ban"]["so_thang_cuon_toi_thieu"])
        dai = dai.merge(self.ds[["ma", "san", "ten", "nganh_cap1", "la_tai_chinh", "trang_thai"]], on="ma", how="left")
        dai["dat_buffett"] = dai["dat_buffett"].astype("float32")
        self.dai = dai
        self.thang_hien_tai = dai["thang"].max()
        # Tháng hiện tại: thanh khoản lấy tới PHIÊN GẦN NHẤT (người dùng đã biết khi đặt lệnh); các tháng quá khứ giữ mốc cuối tháng trước
        gt_moi = gia_thang["gtgd_60"].iloc[-1]
        nay = dai["thang"] == self.thang_hien_tai
        self.gtgd_cuoi_thang_truoc = dai.loc[nay].set_index("ma")["gtgd_60"].copy()
        dai.loc[nay, "gtgd_60"] = dai.loc[nay, "ma"].map(gt_moi).fillna(0).astype("float32")
        self.theo_thang = {t: g.reset_index(drop=True) for t, g in dai.groupby("thang")}
        self.bang_nay = self.theo_thang[self.thang_hien_tai]
        ghi(dai.assign(thang=dai["thang"].astype(str)), "dac_trung_thang.parquet")
        self.tt["dac_trung"] = {"so_dong": int(len(dai)), "so_cot": int(dai.shape[1]), "thang_dau": str(dai["thang"].min()),
                                "thang_hien_tai": str(self.thang_hien_tai), "thang_du_lieu_gia_cuoi": str(self.ls.index.max())}
        self.log(f"Bảng đặc trưng: {len(dai):,} dòng × {dai.shape[1]} cột; tháng hiện tại {self.thang_hien_tai} "
                 f"(giá tới cuối {self.ls.index.max()})")

    # ============================================================ (2) phân tích từng mã
    def phan_tich_tung_ma(self) -> None:
        ch, c = self.ch, self.ch["capm"]
        du_36 = [m for m in self.ls.columns if self.ls[m].notna().sum() >= c["so_thang_toi_thieu"] and m not in self.ma_chan]
        ls_u = self.ls[du_36]
        rr = cs.bang_rui_ro(ls_u.assign(VNINDEX=self.r_tt), ch["co_ban"]["muc_tin_cay_var"], ch["co_ban"]["z_var"], c["so_thang_toi_thieu"])
        rr["ty_le_thang_ls_bang_0"] = rr["ma"].map(self.ty_le_thang_0)
        ghi(rr, "rui_ro_sinh_loi.csv")
        self.capm = cs.bang_capm(ls_u, self.r_tt, self.rf_t, c["newey_west_tre"], c["so_thang_toi_thieu"], c["muc_y_nghia"])
        self.capm = self.capm.merge(self.ds[["ma", "san", "nganh_cap1", "la_tai_chinh"]], on="ma", how="left")
        ghi(self.capm, "capm.csv")
        gan = ls_u.loc[self.ls.index.max() - c["cua_so_gan"] + 1:]
        capm60 = cs.bang_capm(gan, self.r_tt, self.rf_t, c["newey_west_tre"], c["so_thang_toi_thieu"], c["muc_y_nghia"])
        ghi(capm60, "capm_60_thang.csv")
        ghi(cs.do_nhay_rf(ls_u, self.r_tt, self.rf, ch["rf"]["do_nhay"], c["newey_west_tre"], c["so_thang_toi_thieu"]), "capm_do_nhay_rf.csv")
        pt = pd.DataFrame([{"ma": m, **k} for m in du_36 if (k := cs.kiem_dinh_phi_tuyen(self.ls[m], self.r_tt, self.rf_t))])
        pt["phi_tuyen_reset_5pct"] = pt["p_reset"] < 0.05
        ghi(pt, "kiem_dinh_phi_tuyen.csv")
        p = ch["dinh_gia_minh_hoa"]
        ghi_json({**cs.dinh_gia_abc(p), "tham_so": p}, "fcff_fcfe_minh_hoa.json")
        ghi(cs.bang_do_nhay_dinh_gia(p).reset_index().rename(columns={"index": "g_dai_han"}), "fcff_do_nhay_minh_hoa.csv")
        vni = rr[rr["ma"] == "VNINDEX"].iloc[0]
        self.tt["capm"] = {"so_ma": len(self.capm), "beta_trung_vi": float(self.capm["beta"].median()),
                           "r2_trung_vi": float(self.capm["r2"].median()),
                           "so_alpha_y_nghia_tho": int(self.capm["alpha_co_y_nghia_tho"].sum()),
                           "so_alpha_y_nghia_bh": int(self.capm["alpha_co_y_nghia_bh"].sum()),
                           "so_vuot_troi_bh": int(self.capm["vuot_troi"].sum()),
                           "ky_vong_ngau_nhien_5pct": 0.05 * len(self.capm),
                           "so_ma_60_thang": len(capm60), "so_alpha_y_nghia_bh_60_thang": int(capm60["alpha_co_y_nghia_bh"].sum()),
                           "ls_vnindex_nam": float(self.r_tt.dropna().mean() * 12), "rf_nam": self.rf,
                           "ty_le_jb_bac_bo": float((self.capm["p_jarque_bera"] < 0.05).mean()),
                           "ty_le_bp_bac_bo": float((self.capm["p_breusch_pagan"] < 0.05).mean()),
                           "so_ma_phi_tuyen_reset": int(pt["phi_tuyen_reset_5pct"].sum()), "so_ma_kiem_reset": int(len(pt))}
        self.tt["vnindex"] = {k: float(vni[k]) for k in ["tb_nam", "do_lech_nam", "var95_lich_su", "var95_tham_so", "sut_giam_toi_da"]}
        self.log(f"CAPM: {len(self.capm)} mã; alpha có ý nghĩa thô {self.tt['capm']['so_alpha_y_nghia_tho']}, "
                 f"sau BH {self.tt['capm']['so_alpha_y_nghia_bh']}")

    # ============================================================ kiểm chứng điểm bằng lợi suất năm sau
    def _du_dieu_kien_thang(self, t: pd.Period) -> pd.DataFrame:
        """Bảng tháng t với cột du_dieu_kien theo điều kiện mặc định (không nhìn trước)."""
        b, _ = loc.tang_du_dieu_kien(self.theo_thang[t], loc.cau_hinh_mac_dinh(self.ch)["dieu_kien"], cl.chan_toi(self.thang_chan, t))
        return b

    def kiem_chung_diem(self) -> None:
        f = self.ch["fscore"]
        rows = []
        for nam in sorted(self.cs_nam["nam"].unique()):
            t = pd.Period(year=int(nam) + 1, month=f["thang_cong_bo"], freq="M")
            if t not in self.theo_thang:
                continue
            b = self._du_dieu_kien_thang(t)
            ls_sau, du = cs.ls_nam_sau(self.gct, int(nam), f["thang_cong_bo"])
            x = b[b["du_dieu_kien"] & (b["nam_bctc"] == nam)][["ma", "fscore_ty_le", "fscore_9", "dat_buffett"]].copy()
            x["ls_sau"] = x["ma"].map(ls_sau).astype(float)
            x["nam"], x["du_12_thang"] = int(nam), du
            x = x.dropna(subset=["ls_sau"])
            if len(x):
                rows.append(x)
        q = pd.concat(rows, ignore_index=True)
        qf = q.dropna(subset=["fscore_ty_le"]).copy()
        qf["nhom"] = cs.gan_nhom(qf["fscore_ty_le"], f["nhom_thap"], f["nhom_cao"])
        kf = cs.kiem_chung(qf, "nhom", "3_cao", "1_thap", "fscore_ty_le")
        qb = q.dropna(subset=["dat_buffett"]).copy()
        qb["nhom"] = np.where(qb["dat_buffett"] == 1, "Đạt Buffett", "Không đạt")
        kb = cs.kiem_chung(qb, "nhom", "Đạt Buffett", "Không đạt")
        ghi(qf, "kiem_chung_fscore_quan_sat.csv")
        ghi(kf["theo_nhom"], "kiem_chung_fscore_nhom.csv")
        ghi(kf["kiem_dinh"], "kiem_chung_fscore.csv")
        ghi(kb["theo_nhom"], "kiem_chung_buffett_nhom.csv")
        ghi(kb["kiem_dinh"], "kiem_chung_buffett.csv")
        g = kf["kiem_dinh"].set_index("nam").loc["Gộp"]
        gb = kb["kiem_dinh"].set_index("nam").loc["Gộp"]
        self.tt["kiem_chung_fscore"] = {"so_qs": int(g["so_qs"]), "spearman": float(g.get("spearman", np.nan)),
                                        "p_spearman": float(g.get("p_spearman", np.nan)), "chenh_cao_thap": float(g.get("chenh_cao_thap", np.nan)),
                                        "p_welch": float(g.get("p_welch", np.nan)), "so_nam_cao_hon_thap": kf["so_nam_cao_hon_thap"],
                                        "so_nam": kf["so_nam"], "nam": [int(qf["nam"].min()), int(qf["nam"].max())]}
        self.tt["kiem_chung_buffett"] = {"so_qs": int(gb["so_qs"]), "chenh_dat_khong_dat": float(gb.get("chenh_cao_thap", np.nan)),
                                         "p_welch": float(gb.get("p_welch", np.nan)), "so_nam_dat_hon": kb["so_nam_cao_hon_thap"],
                                         "so_nam": kb["so_nam"]}
        self.log(f"Kiểm chứng F-Score: {int(g['so_qs'])} qs, Spearman {g.get('spearman', np.nan):.3f}, "
                 f"cao−thấp {g.get('chenh_cao_thap', np.nan):+.3f} (p {g.get('p_welch', np.nan):.2f})")

    # ============================================================ (3)(4) bộ lọc mặc định hiện tại
    def bo_loc_hien_tai(self) -> None:
        ch = self.ch
        self.cfg = loc.cau_hinh_mac_dinh(ch)
        kq = loc.chay_bo_loc(self.bang_nay, ch, self.cfg, self.ma_chan)
        self.loc_nay = kq
        b = kq["bang"]
        ghi(b.assign(thang=b["thang"].astype(str)), "loc_hien_tai.csv")
        ghi(kq["tang"], "tang_du_dieu_kien.csv")
        ghi(kq["pheu"], "pheu_loc.csv")
        theo_san = b[b["du_dieu_kien"]].groupby("san")["ma"].count().to_dict()
        self.tt["loc"] = {"thang": str(self.thang_hien_tai), "ma_bam_cau_hinh": loc.ma_bam_cau_hinh(self.cfg),
                          "tang": dict(zip(kq["tang"]["tang"], kq["tang"]["so_ma"].astype(int))),
                          "pheu": dict(zip(kq["pheu"]["buoc"], kq["pheu"]["so_ma_con_lai"].astype(int))),
                          "du_dieu_kien_theo_san": theo_san, "so_dat": int(b["dat_tat_ca"].sum()),
                          "top": kq["top"]["ma"].tolist(), "diem_top": dict(zip(kq["top"]["ma"], kq["top"]["diem_xep_hang"].round(2)))}
        self.log(f"Lọc mặc định ({self.thang_hien_tai}): đủ điều kiện {int(b['du_dieu_kien'].sum())}, đạt {int(b['dat_tat_ca'].sum())}; "
                 f"top {self.tt['loc']['top']}")

    # ============================================================ (5) danh mục
    def danh_muc(self) -> None:
        ch, p = self.ch, self.ch["danh_muc"]
        top = self.loc_nay["top"]["ma"].tolist()
        canh_bao = dm.kiem_rang_buoc(len(top), p["san"], p["tran"])
        self.tt["danh_muc"] = {"danh_sach": top, "canh_bao_rang_buoc": canh_bao, "muc_tieu": p["muc_tieu"],
                               "che_do_mu": p["che_do_mu"], "lambda": p["lambda_thu_hep"], "che_do_sigma": p["che_do_sigma"]}
        if canh_bao:
            self.log(f"Danh mục: {canh_bao}")
            return
        kq = dm.xay_danh_muc(self.ls[top], self.r_tt, self.rf, p)
        tt_b = kq["ty_trong"]
        w = tt_b[p["muc_tieu"]]
        gt = dm.giai_thich(w, kq, self.rf, p["san"], p["tran"])
        bien = dm.duong_bien(kq["mu"], kq["cov"], p)
        boot = dm.bootstrap_ty_trong(kq["x"], self.r_tt, self.rf, p, p["muc_tieu"])
        se = dm.sai_so_chuan_mu(kq["x"])
        cov_mau = dm.uoc_luong_sigma(kq["x"], "mau")
        gia_cuoi = self.gia[self.gia["ma"].isin(top)].sort_values("ngay").groupby("ma").last()
        lenh = []
        for pa in tt_b.columns:
            bang, tien = dm.quy_doi_lo(tt_b[pa], gia_cuoi["close"].reindex(tt_b.index), p["von_dau_tu"], p["lo"])
            bang = bang.reset_index().rename(columns={"index": "ma"})
            bang["ngay_gia"] = gia_cuoi["ngay"].reindex(bang["ma"]).dt.strftime("%Y-%m-%d").values
            bang["phuong_an"], bang["tien_mat_con_lai"] = pa, tien
            bang["gtgd_60"] = self.bang_nay.set_index("ma")["gtgd_60"].reindex(bang["ma"]).values
            bang["so_phien_can_mua_GIA_DINH"] = np.ceil(bang["gia_tri"] / (bang["gtgd_60"] * p["ty_le_khop_moi_phien"]))
            lenh.append(bang)
        nay = self.bang_nay.set_index("ma")
        cb = dm.canh_bao_danh_muc(w, nay["gtgd_60"], self.gia[self.gia["ma"].isin(top)], nay["nam_bctc"], p, p["canh_bao"],
                                  ch["dieu_kien_phan_tich"]["gtgd_toi_thieu"])
        ghi(cb, "danh_muc_canh_bao.csv")
        ghi(tt_b.reset_index().rename(columns={"index": "ma"}), "danh_muc_ty_trong.csv")
        ghi(kq["hieu_suat"].reset_index().rename(columns={"index": "phuong_an"}), "danh_muc_hieu_suat.csv")
        ghi(gt.reset_index().rename(columns={"index": "ma"}), "danh_muc_giai_thich.csv")
        ghi(bien, "duong_bien.csv")
        ghi(boot, "danh_muc_bootstrap.csv")
        ghi(se.reset_index().rename(columns={"index": "ma"}), "danh_muc_sai_so_mu.csv")
        ghi(kq["x"].corr().reset_index().rename(columns={"index": "ma"}), "danh_muc_tuong_quan.csv")
        ghi(pd.concat(lenh, ignore_index=True), "lenh_mua_lo100.csv")
        self.tt["danh_muc"].update({
            "ty_trong": tt_b.round(6).to_dict(), "hieu_suat": kq["hieu_suat"].to_dict("index"), "hoi_tu": kq["hoi_tu"],
            "thang_uoc_luong": kq["thang_uoc_luong"], "so_thang_uoc_luong": kq["so_thang_uoc_luong"],
            "so_dieu_kien_lw": float(np.linalg.cond(kq["cov"].values)), "so_dieu_kien_mau": float(np.linalg.cond(cov_mau.values)),
            "ty_le_se_tren_mu_trung_vi": float(se["ty_le_se_tren_mu"].median()),
            "bootstrap_do_lech_ty_trong": boot.std().round(4).to_dict(),
            "rang_buoc_cham": gt["rang_buoc_cham"].to_dict(),
            "tien_mat_con_lai": float(lenh[tt_b.columns.get_loc(p["muc_tieu"])]["tien_mat_con_lai"].iloc[0]),
            "ngay_gia": str(gia_cuoi["ngay"].max().date())})
        self.log(f"Danh mục {p['muc_tieu']}: " + ", ".join(f"{m} {v:.1%}" for m, v in w.sort_values(ascending=False).items()))

    # ============================================================ (6) kiểm thử walk-forward
    def kiem_thu(self) -> None:
        ch, k = self.ch, self.ch["kiem_thu"]
        p = ch["danh_muc"]
        thang_dau = pd.Period(k["thang_bat_dau"], "M")
        thang_cuoi = self.ls.index.max()

        def cfg_kt(cfg: dict) -> dict:
            c = json.loads(json.dumps(cfg))
            c["dieu_kien"]["so_thang_toi_thieu"] = k["so_thang_toi_thieu"]
            return c

        mac_dinh = cfg_kt(self.cfg)
        ds_chien_luoc = {
            "Chia đều toàn bộ nhóm đủ điều kiện": (mac_dinh, "Chia đều", True),
            "Lọc + Chia đều": (mac_dinh, "Chia đều", False),
            "Lọc + Rủi ro thấp nhất": (mac_dinh, "Rủi ro thấp nhất", False),
            "Lọc + Sharpe cao nhất": (mac_dinh, "Sharpe cao nhất", False),
        }
        for ten in ch["chien_luoc_mau"]:
            ds_chien_luoc[ten] = (cfg_kt(loc.cau_hinh_chien_luoc(ch, ten)), p["muc_tieu"], False)
        ds_chien_luoc["Cấu hình hiện tại"] = (mac_dinh, p["muc_tieu"], False)      # đủ sáu nguyên tắc: gồm công tắc M
        ds_chien_luoc["Cấu hình hiện tại, M tắt thì bán hết"] = (mac_dinh, p["muc_tieu"], False)
        che_do = {"Cấu hình hiện tại": k["che_do_m"], "Cấu hình hiện tại, M tắt thì bán hết": "thoat_het"}
        lsm = kn.lich_su_cong_tac_m(self.chi_so, ch["khuyen_nghi"]["ma_thang_cong_tac"])
        self.m_bat = pd.Series(lsm["bat"].values, index=pd.PeriodIndex(lsm["thang"], freq="M"))

        def chay_mot(cfg, pa, chi_dk, phi, che_do_m):
            return kt.mo_phong(self.theo_thang, self.ls, self.r_tt, ch, cfg, p, pa, phi, self.thang_chan, thang_dau, thang_cuoi, chi_dk,
                               ls_giu=self.ls_giu, m_bat=self.m_bat, che_do_m=che_do_m)

        chuoi, vq, nhat_ky, suy_giam, nhay = {}, {}, [], [], []
        for ten, (cfg, pa, chi_dk) in ds_chien_luoc.items():
            kq, nk = chay_mot(cfg, pa, chi_dk, k["phi"], che_do.get(ten, "khong"))
            if ten == "Cấu hình hiện tại":
                ghi(thang_str(kq), "kiem_thu_giao_dich.csv")
                self.tt["giao_dich_m"] = {"so_thang_tat": int((~kq["cong_tac_m"]).sum()), "so_thang": int(len(kq)),
                                          "ty_trong_tien_tb": float(kq["ty_trong_tien"].mean()),
                                          "so_lan_mua_ban": int((kq["giao_dich"] != "").sum())}
            chuoi[ten], vq[ten] = kq["ls_rong"], kq["vong_quay"]
            nhat_ky.append(nk.assign(chien_luoc=ten))
            suy_giam.append(kt.suy_giam_ngoai_mau(nk, kq["ls_rong"], self.rf_t, self.moc_cat).assign(chien_luoc=ten))
            self.log(f"  kiểm thử {ten}: CAGR toàn kỳ {kt.chi_so_hieu_qua(kq['ls_rong'], self.rf_t).get('cagr', np.nan):.1%}")
        cfg, pa, _ = ds_chien_luoc["Cấu hình hiện tại"]
        for phi in [k["phi"]] + k["phi_do_nhay"]:
            r = chuoi["Cấu hình hiện tại"] if phi == k["phi"] else chay_mot(cfg, pa, False, phi, k["che_do_m"])[0]["ls_rong"]
            nhay.append({"chien_luoc": "Cấu hình hiện tại", "phi": phi, **kt.chi_so_hieu_qua(r, self.rf_t, self.r_tt)})
        chuoi["VN-Index"] = self.r_tt.loc[thang_dau:thang_cuoi]
        hq = kt.theo_pha(chuoi, self.moc_cat, self.rf_t, self.r_tt, vq)
        thu_tu = ["Chia đều toàn bộ nhóm đủ điều kiện", "Lọc + Chia đều", "Lọc + Sharpe cao nhất", "Cấu hình hiện tại"]
        abl = pd.concat([kt.bang_ablation(hq, thu_tu, ph).assign(pha=ph) for ph in hq["pha"].unique()], ignore_index=True)
        sg = pd.concat(suy_giam, ignore_index=True)
        ghi(hq, "kiem_thu_hieu_qua.csv")
        ghi(thang_str(pd.DataFrame(chuoi)), "kiem_thu_loi_suat_thang.csv")
        ghi(kt.loi_suat_theo_nam(chuoi).reset_index().rename(columns={"thang": "nam", "index": "nam"}), "kiem_thu_theo_nam.csv")
        ghi(pd.concat(nhat_ky, ignore_index=True), "kiem_thu_nhat_ky.csv")
        ghi(sg, "kiem_thu_suy_giam.csv")
        ghi(abl, "kiem_thu_ablation.csv")
        ghi(pd.DataFrame(nhay), "kiem_thu_do_nhay_phi.csv")
        so_huy = int((self.ds["trang_thai"] != "listed").sum())
        co_gia_huy = int(self.ds.loc[self.ds["trang_thai"] != "listed", "ma"].isin(self.gct.columns).sum())
        sai_lech = pd.DataFrame([
            {"sai_lech": "Nhìn trước (look-ahead)", "trang_thai": "ĐÃ xử lý",
             "cach_xu_ly": "BCTC năm N chỉ dùng từ tháng 5/N+1; giá và rủi ro tới cuối tháng trước; danh sách mã bị chặn chỉ gồm mã đã lộ "
                           "lỗi trước tháng đang xét; ước lượng danh mục chỉ dùng dữ liệu tới t−1. Kiểm bằng tests/test_nghiem_thu.py, "
                           "tests/test_kiem_thu.py và tests/test_phieu_nhan_xet.py"},
            {"sai_lech": "Sống sót và chọn lọc danh sách", "trang_thai": "ĐÃ xử lý MỘT PHẦN",
             "cach_xu_ly": f"Danh sách gồm {so_huy} mã đã huỷ niêm yết, {co_gia_huy} mã trong đó còn giá ở nguồn. Mã ngừng giao dịch khi đang "
                           f"nắm giữ bị ghi lỗ {k['ty_le_mat_khi_huy']:.0%} (GIẢ ĐỊNH của nhóm; vì sao phải tính: Shumway, 1997). Mã huỷ niêm yết mà nguồn không còn giá vẫn thiếu."},
            {"sai_lech": "Đào bới dữ liệu (data snooping)", "trang_thai": "ĐÃ xử lý",
             "cach_xu_ly": "Ngưỡng mặc định đặt trước trong cau_hinh.yaml và không đổi sau khi xem kết quả; mọi phép thử độ nhạy được công bố đủ, "
                           "kể cả cấu hình kém hơn; web đếm số cấu hình đã thử trong phiên và cảnh báo"},
            {"sai_lech": "Bỏ qua chi phí", "trang_thai": "ĐÃ xử lý",
             "cach_xu_ly": f"Phí {k['phi']:.1%} trên phần danh mục thay đổi, tính cả các lần mua bán do công tắc M; mã thanh khoản thấp còn "
                           "rủi ro trượt giá lớn hơn mức phí giả định"}])
        ghi(sai_lech, "kiem_thu_sai_lech.csv")
        hq_i = hq.set_index(["pha", "chien_luoc"])
        self.tt["kiem_thu"] = {
            "thang_dau": str(thang_dau), "thang_cuoi": str(thang_cuoi), "moc_cat": str(self.moc_cat),
            "chi_so": hq_i[["cagr", "do_lech_nam", "sharpe", "sut_giam_lon_nhat"]].to_dict("index"),
            "suy_giam_tb": sg.groupby(["chien_luoc", "pha"])["suy_giam"].mean().to_dict(),
            "thua_vnindex_toan_ky": bool(hq_i.loc[("Toàn kỳ", "Cấu hình hiện tại"), "cagr"] < hq_i.loc[("Toàn kỳ", "VN-Index"), "cagr"]),
            "do_nhay_phi": {str(r["phi"]): r["cagr"] for r in nhay},
            "ngay_chay": self.luc_chay, "ma_bam_tham_so": self.ma_bam, "che_do_m": k["che_do_m"], "ty_le_mat_khi_huy": k["ty_le_mat_khi_huy"]}
        self.log("Kiểm thử toàn kỳ: " + ", ".join(f"{t} {hq_i.loc[('Toàn kỳ', t), 'cagr']:.1%}" for t in chuoi))

    # ============================================================ predict
    def du_bao(self) -> None:
        ch, p = self.ch, self.ch["du_bao"]
        dk = self.cfg["dieu_kien"]
        lo = self.dai["ma"].map(self.thang_chan)                        # tháng lộ lỗi; NaT = chưa từng lộ lỗi
        x = self.dai[(self.dai["gtgd_60"] >= dk["gtgd_toi_thieu"]) & ~(lo.notna() & (lo < self.dai["thang"]))]
        mau = db.tao_mau(x, self.ls)
        mau = mau.dropna(subset=["ls_thang_truoc"])
        mau = db.chuan_hoa_cheo(mau, db.DAC_TRUNG, tuple(p["winsor"]))
        tr, te = db.chia_theo_thoi_gian(mau, self.moc_cat, p["khoang_cach_thang"])
        so_tr_goc = len(tr)
        tr = db.lay_mau_train(tr, p["so_qs_train_toi_da"], p["random_state"])
        kq, te_du = db.huan_luyen_danh_gia(tr, te, p)
        kq["so_qs_train_truoc_lay_mau"] = so_tr_goc
        ghi(db.duong_cong_do_sau(tr, te, p), "du_bao_do_sau.csv")
        m = kq["mo_hinh"]
        tot_hon = max(m["random_forest"]["test"]["r2_so_voi_ngay_tho"], m["hoi_quy_tuyen_tinh"]["test"]["r2_so_voi_ngay_tho"]) > 0
        kq["ket_luan"] = ("Mô hình tốt hơn phương án ngây thơ ngoài mẫu một mức nhỏ; chỉ dùng tham khảo." if tot_hon else
                          "Mô hình KHÔNG tốt hơn phương án ngây thơ ngoài mẫu (R² so với ngây thơ ≤ 0): không đưa vào robot.")
        ghi_json(kq, "du_bao.json")
        ic = te_du.groupby("thang")[["du_random_forest", "du_hoi_quy_tuyen_tinh", "ls_muc_tieu"]].apply(lambda g: pd.Series({
            "ic_rf": g[["du_random_forest", "ls_muc_tieu"]].corr("spearman").iloc[0, 1],
            "ic_lr": g[["du_hoi_quy_tuyen_tinh", "ls_muc_tieu"]].corr("spearman").iloc[0, 1], "so_ma": len(g)}))
        ghi(ic.reset_index().assign(thang=lambda d: d["thang"].astype(str)), "du_bao_ic_thang.csv")
        self.tt["du_bao"] = {"rf_test": m["random_forest"]["test"], "lr_test": m["hoi_quy_tuyen_tinh"]["test"],
                             "rf_train": m["random_forest"]["train"], "ngay_tho_test": m["ngay_tho"]["test"],
                             "ic_rf": m["random_forest"]["ic_tb"], "t_ic_rf": m["random_forest"]["t_ic"],
                             "top_bottom_rf": m["random_forest"]["top_bottom_tb_thang"], "t_top_bottom_rf": m["random_forest"]["t_top_bottom"],
                             "so_qs_train": kq["so_qs_train"], "so_qs_train_truoc_lay_mau": so_tr_goc, "so_qs_test": kq["so_qs_test"],
                             "thang_train": kq["thang_train"], "thang_test": kq["thang_test"], "ket_luan": kq["ket_luan"]}
        self.log(f"Predict: RMSE test RF {m['random_forest']['test']['rmse']:.4f}, ngây thơ {m['ngay_tho']['test']['rmse']:.4f}; "
                 f"IC {m['random_forest']['ic_tb']:.3f}")

    # ============================================================ (7) robot khuyến nghị
    def robot(self) -> None:
        ch = self.ch
        gt = self.cfg["dieu_kien"]["gtgd_toi_thieu"]
        b, m = kn.khuyen_nghi_thang(self.bang_nay, self.chi_so, self.r_tt, self.thang_hien_tai, ch, gt)
        b = b[b["gia_cuoi"].notna() & ~b["ma"].isin(self.ma_chan)]
        cot = ["ma", "san", "ten", "nganh_cap1", "la_tai_chinh", "gtgd_60", "fscore_ty_le", "fscore_9", "dat_buffett", "beta_36",
               "sharpe_36", "sharpe_vnindex_36", "gia_tren_ma50", "rsi14"] + list(kn.TEN_DK) + \
              ["so_dk_tuy_chon_dat", "so_dk_tuy_chon_ap_dung", "so_dk_can_de_mua", "khuyen_nghi", "ly_do", "canh_bao"]
        ghi(b[cot], "khuyen_nghi.csv")
        ghi_json(m, "cong_tac_m.json")
        # Lịch sử và kiểm chứng công tắc M (xu hướng thị trường chung)
        lsm = kn.lich_su_cong_tac_m(self.chi_so, ch["khuyen_nghi"]["ma_thang_cong_tac"])
        ghi(lsm, "cong_tac_m_lich_su.csv")
        # kiểm chứng chỉ trên các tháng ĐỦ dữ liệu (như mọi phần khác); tháng đang dở chỉ dùng để hiện trạng thái
        kcm = kn.kiem_chung_cong_tac_m(lsm[lsm["thang"] <= str(self.ls.index.max())].reset_index(drop=True), self.rf_t)
        self.tt["cong_tac_m"] = kcm
        self.log(f"Công tắc M {kcm['thang_dau']}→{kcm['thang_cuoi']}: bật {kcm['ty_le_bat']:.0%} số tháng; theo M CAGR "
                 f"{kcm['theo_cong_tac_m']['cagr']:.1%} (sụt {kcm['theo_cong_tac_m']['sut_giam_lon_nhat']:.0%}) vs mua giữ "
                 f"{kcm['mua_va_giu_vnindex']['cagr']:.1%} (sụt {kcm['mua_va_giu_vnindex']['sut_giam_lon_nhat']:.0%})")
        f = ch["fscore"]
        rows = []
        for t in sorted(self.theo_thang):
            if t.month != f["thang_cong_bo"] or t + 0 > self.ls.index.max():
                continue
            r, _ = kn.khuyen_nghi_thang(self.theo_thang[t], self.chi_so, self.r_tt, t, ch, gt)
            r = r[r["gia_cuoi"].notna() & ~r["ma"].isin(cl.chan_toi(self.thang_chan, t))]
            ls_sau, du = cs.ls_nam_sau(self.gct, t.year - 1, f["thang_cong_bo"])
            r["ls_sau"] = r["ma"].map(ls_sau).astype(float)
            r["nam"], r["du_12_thang"] = t.year, du
            x = r[["ma", "nam", "khuyen_nghi", "ls_sau", "du_12_thang"]].dropna(subset=["ls_sau"])
            if len(x):
                rows.append(x)
        kr = pd.concat(rows, ignore_index=True)
        kc = cs.kiem_chung(kr, "khuyen_nghi", "Mua", "Tránh")
        ghi(kr, "kiem_chung_robot_quan_sat.csv")
        ghi(kc["theo_nhom"], "kiem_chung_robot_nhom.csv")
        ghi(kc["kiem_dinh"], "kiem_chung_robot.csv")
        gop = kc["theo_nhom"][kc["theo_nhom"]["nam"] == "Gộp"].set_index("khuyen_nghi")
        self.tt["robot"] = {"thang": str(self.thang_hien_tai), "dem": b["khuyen_nghi"].value_counts().to_dict(),
                            "mua": b.loc[b["khuyen_nghi"] == "Mua", "ma"].tolist(), "cong_tac_m": m,
                            "kiem_chung_gop": gop[["so_qs", "ls_tb", "ls_trung_vi"]].to_dict("index"),
                            "kiem_chung_mua_tranh": kc["kiem_dinh"].set_index("nam").loc["Gộp"].to_dict()}
        self.log(f"Robot {self.thang_hien_tai}: {self.tt['robot']['dem']}; công tắc M {'BẬT' if m['bat'] else 'TẮT'}")

    # ============================================================ kết thúc
    def ket_thuc(self) -> None:
        self.tt["thong_tin"] = {"ngay_du_lieu_cuoi": str(self.ngay_cuoi.date()), "thang_cuoi_du": str(self.ls.index.max()),
                                "thang_dau": str(self.ls.index.min()), "so_thang": int(self.ls.shape[0]),
                                "thoi_diem_tai": self.meta.get("thoi_diem_tai"), "nguon": self.meta.get("nguon_tom_tat"),
                                "so_ma_theo_san": self.meta.get("so_ma_theo_san"), "rf_nam": self.rf, "rf_nhan": self.ch["rf"]["nhan"],
                                "ty_le_tai_xong": self.meta.get("ty_le_hoan_thanh_phan_tram"),
                                "thoi_gian_chay_giay": round(time.time() - self.t0, 1), "ngay_chay": self.luc_chay,
                                "ma_bam_tham_so": self.ma_bam}
        ghi_json(self.tt, "tom_tat.json")
        kt_ = self.tt["kiem_thu"]["chi_so"]
        goc = {"tang_du_dieu_kien": self.tt["loc"]["tang"], "pheu_loc": self.tt["loc"]["pheu"],
               "ty_trong_mac_dinh": self.tt["danh_muc"].get("ty_trong", {}).get(self.ch["danh_muc"]["muc_tieu"], {}),
               "kiem_thu": {f"{pha} | {cl_}": {"cagr": v["cagr"], "sharpe": v["sharpe"]}
                            for (pha, cl_), v in kt_.items() if cl_ in ("Cấu hình hiện tại", "VN-Index")}}
        ghi_json(goc, "ket_qua_goc.json")
        self.log(f"XONG các bước tính, {len(DA_GHI)} tệp kết quả")
        self.ghi_nhat_ky()
        DA_GHI.add("danh_sach_tep.json")
        with open(KET_QUA / "danh_sach_tep.json", "w", encoding="utf-8") as f:
            json.dump(sorted(DA_GHI), f, ensure_ascii=False, indent=1)


def chay(ch: dict | None = None, bo_du_bao: bool = False) -> dict:
    """Chạy toàn bộ pipeline; trả tóm tắt."""
    ch = ch or doc_cau_hinh()
    KET_QUA.mkdir(exist_ok=True)
    s = PhienChay(ch)
    buoc = [s.doc_du_lieu, s.kiem_tra_chat_luong, s.chi_so_nam, s.dac_trung, s.phan_tich_tung_ma, s.kiem_chung_diem,
            s.bo_loc_hien_tai, s.danh_muc, s.kiem_thu] + ([] if bo_du_bao else [s.du_bao]) + [s.robot, s.ket_thuc]
    for b in buoc:
        try:
            b()
        except Exception as e:                       # ghi lại bước hỏng rồi dừng, không chạy tiếp trên kết quả dở dang
            s.log(f"LỖI ở bước {b.__name__}: {type(e).__name__}: {e}")
            s.ghi_nhat_ky()
            raise
    return s.tt


if __name__ == "__main__":
    chay(bo_du_bao="--bo_du_bao" in sys.argv)
    sys.exit(0)
