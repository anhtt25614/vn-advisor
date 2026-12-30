"""Chatbot hỏi đáp bằng LUẬT (không gọi AI ngoài, không cần khoá, tái lập được).

hieu(cau)  : chuẩn hoá bỏ dấu → nhận mã (viết hoa ưu tiên; viết thường chỉ khi không trùng từ thường hoặc có chữ "mã" đứng trước;
             tên công ty/biệt danh) → tách câu ghép thành nhiều ý (mỗi ý một ý định, mã thiếu thì kế thừa) → nhận ngưỡng, số mã, vốn, năm.
tra_loi()  : mỗi ý trả lời theo mẫu: Kết luận → Con số (≥ 2 số thật, có nguồn) → Vì sao (ngưỡng, phân vị, lý thuyết) → Ý nghĩa → Giới hạn.
Mọi con số lấy từ ket_qua/ (do pipeline tính) hoặc gọi lại hàm lõi trong loi/; được ghi vào danh sách so_lieu để kiểm.
"""
import json
import math
import re
import unicodedata

import numpy as np
import pandas as pd

from loi import danh_muc as dm
from loi import kien_thuc as kt
from loi import loc
from loi.du_lieu import DATA, KET_QUA, doc_cau_hinh, doc_danh_sach, doc_gia, doc_loi_suat_thang, doc_metadata

CANH_BAO = "Ứng dụng phục vụ học tập, dựa trên dữ liệu quá khứ, không phải khuyến nghị đầu tư."
NGOAI_PHAM_VI = ("ngan_han", "khong_lien_quan")
UU_TIEN = ["ngan_han", "khong_lien_quan", "giai_thich_ty_trong", "neu_thi", "so_sanh", "danh_muc", "loc", "xep_hang", "kiem_chung", "kiem_thu", "du_bao",
           "dinh_gia", "khuyen_nghi", "fscore", "buffett", "capm", "rui_ro", "thanh_khoan", "ky_thuat", "thi_truong", "du_lieu",
           "gioi_han", "phuong_phap", "thuat_ngu", "huong_dan", "tong_quan"]
NGUONG_TU = [  # (mẫu từ khoá đã bỏ dấu, id chỉ số trong sổ đăng ký)
    (r"roe (?:nam )?thap nhat|roe min", "roe_min5"), (r"roe(?: binh quan)?(?: 5 nam)?", "roe_tb5"),
    (r"\bno(?: phai tra)?(?: ?(?:/|tren) ?(?:tong )?(?:tai san|ts))?", "no_ts"), (r"f-?\s?score", "fscore"),
    (r"\bbeta", "beta"), (r"sharpe", "sharpe"), (r"thanh khoan|gtgd", "thanh_khoan"), (r"tang truong(?: doanh thu)?", "tang_truong_dt"),
    (r"\brsi", "rsi"), (r"dong luong|momentum", "dong_luong"), (r"bien dong|do lech chuan|sigma", "sigma_nam"),
    (r"sut giam|drawdown", "sut_giam"), (r"\balpha", "alpha")]
TOAN_TU = r"\s*(>=|<=|>|<|=|tren|duoi|lon hon|nho hon|it nhat|toi thieu|toi da|khong qua|xuong|len|bang|tu|cao hon|thap hon)?\s*"
SO = r"(-?\d+(?:[.,]\d+)?)\s*(%|ty|trieu)?"
LON = {">=", ">", "tren", "lon hon", "it nhat", "toi thieu", "tu", "cao hon"}
NHO = {"<=", "<", "duoi", "nho hon", "toi da", "khong qua", "thap hon"}


# ===================================================================== tiện ích
def bo_dau(s: str) -> str:
    """Bỏ dấu tiếng Việt, chữ thường."""
    s = unicodedata.normalize("NFD", str(s).replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


def _so_vn(x: str) -> float:
    """'0,5' hoặc '1.5' -> float."""
    return float(x.replace(",", "."))


class SoLieu:
    """Ghi nhận mọi con số đưa vào câu trả lời: (nhãn, giá trị, chuỗi hiển thị, nguồn)."""

    def __init__(self):
        self.ds: list[dict] = []

    def them(self, nhan: str, gia_tri, kieu: str, nguon: str) -> str:
        """Định dạng số theo kiểu ('%', 'x2', 'x3', 'so', 'ty', 'dong', 'p') và ghi nhận; trả chuỗi hiển thị."""
        if gia_tri is None or (isinstance(gia_tri, float) and math.isnan(gia_tri)):
            return "không có dữ liệu"
        v = float(gia_tri)
        chuoi = {"%": f"{v * 100:.1f}%", "x2": f"{v:.2f}", "x3": f"{v:.3f}", "so": f"{v:,.0f}", "ty": f"{v / 1e9:,.2f} tỷ đồng",
                 "dong": f"{v:,.0f} đồng", "p": f"{v:.3f}", "x1": f"{v:.1f}"}[kieu]
        self.ds.append({"nhan": nhan, "gia_tri": v, "chuoi": chuoi, "nguon": nguon})
        return chuoi


# ===================================================================== dữ liệu cho chatbot
class Kho:
    """Bảng kết quả pipeline cho chatbot (đọc một lần, dùng lại)."""

    def __init__(self, ch: dict | None = None):
        self.ch = ch or doc_cau_hinh()
        doc = lambda t: pd.read_csv(KET_QUA / t, encoding="utf-8")
        self.bang = doc("loc_hien_tai.csv").set_index("ma", drop=False)
        self.capm = doc("capm.csv").set_index("ma")
        self.rr = doc("rui_ro_sinh_loi.csv").set_index("ma")
        self.csn = doc("chi_so_nam.csv")
        self.kn = doc("khuyen_nghi.csv").set_index("ma")
        self.dm_gt = doc("danh_muc_giai_thich.csv").set_index("ma") if (KET_QUA / "danh_muc_giai_thich.csv").exists() else pd.DataFrame()
        self.dm_hs = doc("danh_muc_hieu_suat.csv").set_index("phuong_an") if (KET_QUA / "danh_muc_hieu_suat.csv").exists() else pd.DataFrame()
        self.kt_hq = doc("kiem_thu_hieu_qua.csv")
        self.kt_sg = doc("kiem_thu_suy_giam.csv")
        self.kc_f = doc("kiem_chung_fscore.csv").set_index("nam")
        self.kc_r = doc("kiem_chung_robot_nhom.csv")
        with open(KET_QUA / "tom_tat.json", encoding="utf-8") as f:
            self.tt = json.load(f)
        with open(KET_QUA / "fcff_fcfe_minh_hoa.json", encoding="utf-8") as f:
            self.fcff = json.load(f)
        self.du_bao = json.load(open(KET_QUA / "du_bao.json", encoding="utf-8")) if (KET_QUA / "du_bao.json").exists() else {}
        self.meta = doc_metadata()
        self.ds = doc_danh_sach().set_index("ma", drop=False)
        self.ls = doc_loi_suat_thang()
        self.cac_ma = set(self.ds.index)
        self.ma_bi_chan = set(self.tt["chat_luong"]["ma_bi_chan"])
        self.cfg = loc.cau_hinh_mac_dinh(self.ch)
        self.so_dk = {c["id"]: c for c in loc.so_dang_ky(self.ch)}
        self.biet_danh = dict(kt.BIET_DANH)
        for m, ten in zip(self.ds["ma"], self.ds["ten"]):
            t = re.sub(r"^(cong ty co phan|ctcp|tong cong ty|cong ty)\s+", "", bo_dau(ten)).strip()
            if len(t.split()) >= 3:
                self.biet_danh.setdefault(t, m)

    def du_dk(self) -> pd.DataFrame:
        """Nhóm cổ phiếu đủ điều kiện phân tích (cấu hình mặc định, tháng hiện tại)."""
        return self.bang[self.bang["du_dieu_kien"]]

    def phan_vi(self, cot: str, ma: str, nhom: pd.DataFrame | None = None) -> float:
        """Phân vị (0–100) của mã theo cột, so với nhóm đủ điều kiện (mặc định)."""
        x = (nhom if nhom is not None else self.du_dk())[cot].dropna()
        if ma not in x.index:
            x = pd.concat([x, self.bang.loc[[ma], cot].dropna()]) if ma in self.bang.index else x
        if ma not in x.index:
            return np.nan
        return float(x.rank(pct=True)[ma] * 100)


# ===================================================================== hiểu câu hỏi
def nhan_ma(doan: str, kho_ma: set, biet_danh: dict) -> list[str]:
    """Nhận mã trong một đoạn câu (giữ thứ tự xuất hiện)."""
    n = bo_dau(doan)
    ket = []
    toan_hoa = doan.isupper() and len(doan) > 12
    for mm in re.finditer(r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9]{2})(?![A-Za-z0-9])", doan):
        tk = mm.group(1)
        up = tk.upper()
        if up not in kho_ma:
            continue
        truoc = bo_dau(doan[max(0, mm.start() - 12):mm.start()])
        co_tien_to = any(truoc.endswith(t) for t in kt.TIEN_TO_MA)
        if co_tien_to:                                   # "mã hai", "cổ phiếu fpt": luôn là mã
            ket.append(up)
        elif tk.isupper() and not toan_hoa:              # viết HOA: là mã, trừ viết tắt tài chính (ROE, VAR...)
            if up not in kt.VIET_TAT:
                ket.append(up)
        elif tk.lower() not in kt.TU_THUONG and up not in kt.VIET_TAT:   # viết thường: chỉ khi không trùng từ thường
            ket.append(up)
    for ten in sorted(biet_danh, key=len, reverse=True):  # tên công ty/biệt danh, dài trước để "masan consumer" thắng "masan"
        if re.search(rf"(?<![a-z0-9]){re.escape(ten)}(?![a-z0-9])", n):
            if biet_danh[ten] in kho_ma:
                ket.append(biet_danh[ten])
            n = n.replace(ten, " ")
    return list(dict.fromkeys(ket))


def nhan_nguong(n: str, so_dk: dict) -> dict:
    """Ngưỡng người dùng nói, theo id chỉ số: {"roe_tb5": (huong, gia_tri đơn vị nhập)}."""
    kq = {}
    for mau, cid in NGUONG_TU:
        for m in re.finditer(f"(?:{mau})" + TOAN_TU + SO, n):
            tt, so, dv = m.group(1), _so_vn(m.group(2)), m.group(3)
            c = so_dk[cid]
            if dv == "trieu":
                so = so / 1000
            if c["don_vi"].startswith("%") and dv != "%" and abs(so) <= 1 and cid not in ("fscore",):
                so = so * 100
            huong = ">=" if tt in LON else "<=" if tt in NHO else c["huong"]
            if cid in kq:
                continue
            kq[cid] = (huong, so)
    return kq


def nhan_so_lieu_khac(n: str) -> dict:
    """Số mã N, vốn, năm, khoảng năm."""
    kq = {}
    m = re.search(r"top\s*(\d+)|(\d+)\s*ma\b|chon\s*(\d+)", n)
    if m:
        kq["so_ma"] = int(next(g for g in m.groups() if g))
    m = re.search(r"von\s*(?:la\s*)?(\d+(?:[.,]\d+)?)\s*(ty|trieu)", n)
    if m:
        kq["von"] = _so_vn(m.group(1)) * (1e9 if m.group(2) == "ty" else 1e6)
    m = re.search(r"tu\s*(?:nam\s*)?(20\d\d)\s*(?:den|toi|-)\s*(20\d\d)", n)
    if m:
        kq["khoang_nam"] = (int(m.group(1)), int(m.group(2)))
    nam = re.findall(r"\b(20[12]\d)\b", n)
    if nam:
        kq["nam"] = int(nam[0])
    return kq


CHU_DE_RIENG = {"gioi_han", "du_lieu", "huong_dan", "kiem_thu", "du_bao", "dinh_gia", "thi_truong", "kiem_chung"}


def nhan_y_dinh(n: str, co_ma: bool) -> list[str]:
    """Các ý định trong một đoạn (đã bỏ dấu), sắp theo ưu tiên."""
    nn = " " + n + " "
    ds = [y for y, tu in kt.Y_DINH.items() if any(t in nn for t in tu)]
    for y in NGOAI_PHAM_VI:                             # nằm ngoài việc ứng dụng làm: trả lời thẳng, không ghép với ý định khác
        if y in ds:
            return [y]
    if co_ma and re.search(r"(vi sao|tai sao|ly do)( \w+){0,2} (chon|mua|nam giu)\b", nn):   # "Vì sao chọn MCH?": hỏi đúng mã đó
        return ["giai_thich_ty_trong"]
    if "thuat_ngu" in ds and set(ds) & CHU_DE_RIENG:   # "giới hạn của ứng dụng là gì": hỏi chủ đề, không hỏi định nghĩa
        ds.remove("thuat_ngu")
    if "phuong_phap" in ds and re.search(r"phuong phap|ly thuyet", nn):   # "phương pháp Markowitz": hỏi phương pháp
        return ["phuong_phap"] + sorted(set(ds) - {"phuong_phap", "danh_muc"}, key=UU_TIEN.index)
    if "thuat_ngu" in ds:
        if co_ma:      # "beta của FPT là gì": hỏi số liệu, không hỏi định nghĩa
            ds.remove("thuat_ngu")
            ds = ds or ["tong_quan"]
        else:          # "beta là gì": hỏi định nghĩa
            return ["thuat_ngu"] + sorted(set(ds) - {"thuat_ngu"}, key=UU_TIEN.index)
    if re.search(r"(vi sao|tai sao).{0,25}\d+([.,]\d+)?\s*%", nn) and co_ma:
        ds = ["giai_thich_ty_trong"] + [y for y in ds if y != "giai_thich_ty_trong"]
    return sorted(set(ds), key=UU_TIEN.index)


TACH = r"(?:;|\?|\.(?!\d)|,(?!\d)|\bvà\b|\bva\b|\brồi\b|\broi\b|\bsau đó\b|\bsau do\b|\bđồng thời\b)"


def hieu(cau: str, kho_ma: set, biet_danh: dict | None = None, so_dk: dict | None = None, ngu_canh: dict | None = None) -> dict:
    """Phân tích câu hỏi thành danh sách ý: mỗi ý {y_dinh, khia_canh, ma, nam, nguong, vi_sao, doan}."""
    biet_danh = biet_danh or kt.BIET_DANH
    so_dk = so_dk or {c["id"]: c for c in loc.so_dang_ky(doc_cau_hinh())}
    ngu_canh = ngu_canh if ngu_canh is not None else {}
    doan_ds = [d.strip() for d in re.split(TACH, cau, flags=re.IGNORECASE) if d and d.strip()]
    toan = bo_dau(cau)
    chung = nhan_so_lieu_khac(toan)
    y_list: list[dict] = []
    ma_cho = []           # mã xuất hiện trước khi có ý định nào
    for d in doan_ds:
        n = bo_dau(d)
        ma = nhan_ma(d, kho_ma, biet_danh)
        if "cong ty abc" in n:          # "công ty ABC" là doanh nghiệp MINH HOẠ của phần định giá, không phải mã ABC
            ma = [m for m in ma if m != "ABC"]
        # bỏ chữ của mã đã nhận ra trước khi tìm ý định ("Phân tích mã TOP" không phải câu xếp hạng "top")
        n_y = bo_dau(re.sub(r"\b(" + "|".join(map(re.escape, ma)) + r")\b", " ", d, flags=re.IGNORECASE)) if ma else n
        yd = nhan_y_dinh(n_y, bool(ma))
        nguong = nhan_nguong(n, so_dk)
        vi_sao = any(v in n for v in kt.VI_SAO)
        khac = nhan_so_lieu_khac(n)
        if nguong and not yd:
            yd = ["loc"]
        if not yd:
            if y_list:   # đoạn chỉ có mã/năm/"vì sao": gộp vào ý trước
                y = y_list[-1]
                y["ma"] = list(dict.fromkeys(y["ma"] + ma))
                y["vi_sao"] |= vi_sao
                y["nam"] = y["nam"] or khac.get("nam")
                y["doan"] += ", " + d
            else:          # mã đứng trước ý định đầu tiên: để dành cho ý đầu tiên
                ma_cho += ma
            continue
        chinh = yd[0]
        khia = [y for y in yd[1:] if y in kt.KHIA_CANH]
        if y_list and y_list[-1]["y_dinh"] == "so_sanh" and (set(yd) - {"so_sanh"}) <= set(kt.KHIA_CANH) and chinh != "giai_thich_ty_trong":
            y = y_list[-1]   # khía cạnh bổ sung cho câu so sánh trước
            y["khia_canh"] = list(dict.fromkeys(y["khia_canh"] + [x for x in yd if x != "so_sanh"]))
            y["ma"] = list(dict.fromkeys(y["ma"] + ma))
            y["vi_sao"] |= vi_sao
            y["doan"] += ", " + d
            continue
        if y_list and y_list[-1]["y_dinh"] == chinh and not ma and not nguong:   # cùng ý định nối tiếp: gộp
            y_list[-1]["doan"] += ", " + d
            y_list[-1]["vi_sao"] |= vi_sao
            continue
        y_list.append({"y_dinh": chinh, "khia_canh": khia, "ma": list(dict.fromkeys(ma_cho + ma)), "nam": khac.get("nam"),
                       "nguong": nguong, "vi_sao": vi_sao, "doan": d, "phu": yd[1:]})
        ma_cho = []
    if not y_list:   # không thấy ý định: "còn HPG thì sao?" -> dùng ý định trước; có mã -> tổng quan
        ma = list(dict.fromkeys(ma_cho))
        hoi_vi_sao = any(v in toan for v in kt.VI_SAO)
        if not ma and hoi_vi_sao and ngu_canh.get("y_dinh"):   # "Vì sao vậy?": hỏi lý do của câu trước
            ma = list(ngu_canh.get("ma", []))
            y_list.append({"y_dinh": ngu_canh["y_dinh"], "khia_canh": ngu_canh.get("khia_canh", []), "ma": ma,
                           "nam": chung.get("nam"), "nguong": {}, "vi_sao": True, "doan": cau, "phu": [],
                           "ke_thua_y_dinh": True, "ma_ke_thua": bool(ma)})
        elif ma:
            y_list.append({"y_dinh": ngu_canh.get("y_dinh") or "tong_quan", "khia_canh": ngu_canh.get("khia_canh", []), "ma": ma,
                           "nam": chung.get("nam"), "nguong": {}, "vi_sao": any(v in toan for v in kt.VI_SAO), "doan": cau,
                           "phu": [], "ke_thua_y_dinh": True})
    # kế thừa mã cho ý cần mã mà thiếu: từ ý trước, rồi từ câu trước
    truoc = list(ngu_canh.get("ma", []))
    for y in y_list:
        if not y["ma"] and y["y_dinh"] in kt.CAN_MA:
            y["ma"] = list(truoc)
            y["ma_ke_thua"] = bool(truoc)
        if y["ma"]:
            truoc = y["ma"]
        y["nam"] = y["nam"] or chung.get("nam")
        y["so_ma"] = chung.get("so_ma")
        y["von"] = chung.get("von")
        y["khoang_nam"] = chung.get("khoang_nam")
    return {"cau": cau, "y": y_list, "ma": list(dict.fromkeys(m for y in y_list for m in y["ma"])),
            "y_dinh": [y["y_dinh"] for y in y_list]}


# ===================================================================== trả lời từng ý định
def _khoi(tieu_de: str, ket_luan: str, con_so: list[str], vi_sao: str, y_nghia: str, gioi_han: str, nguon: str) -> str:
    """Ghép một khối trả lời theo mẫu bắt buộc."""
    return (f"**{tieu_de}**\n\n- **Kết luận:** {ket_luan}\n- **Con số:** {'; '.join(con_so)} _(nguồn: {nguon})_\n"
            f"- **Vì sao:** {vi_sao}\n- **Ý nghĩa thực tế:** {y_nghia}\n- **Giới hạn:** {gioi_han}")


def _ten(kho: Kho, ma: str) -> str:
    return f"{ma} ({kho.ds.loc[ma, 'ten']})" if ma in kho.ds.index else ma


def _thieu_ma(kho: Kho, s: SoLieu, y: str) -> str:
    """Câu trả lời khi ý định cần mã mà không có mã nào (vẫn có số thật để gợi ý)."""
    n = s.them("số mã đủ điều kiện", len(kho.du_dk()), "so", "ket_qua/loc_hien_tai.csv")
    t = s.them("tổng số mã trong danh sách", len(kho.ds), "so", "data/danh_sach_ma.csv")
    return _khoi("Chưa rõ mã cổ phiếu", "Bot chưa nhận ra mã nào trong câu hỏi.", [f"danh sách có {t} mã", f"{n} mã đủ điều kiện phân tích"],
                 "Mã cần viết HOA (ví dụ FPT) hoặc kèm chữ 'mã' (ví dụ 'mã hai'); có thể dùng tên công ty như 'Hòa Phát'.",
                 "Hỏi lại kèm mã, ví dụ: 'Beta của FPT?'.", "Mã viết thường trùng từ tiếng Việt bị bỏ qua để tránh nhầm.", "danh sách mã")


def _khong_du_lieu(kho: Kho, s: SoLieu, y: dict) -> str:
    """Mã có trong danh sách nhưng thiếu số liệu cho ý định này (ví dụ chưa đủ 36 tháng, bị chặn, không giao dịch)."""
    khoi = []
    for ma in y["ma"][:5]:
        so_thang = s.them(f"{ma} so thang ls", kho.ls[ma].notna().sum() if ma in kho.ls else 0, "so", "loi_suat_thang.parquet")
        gt = s.them(f"{ma} gtgd_60", kho.bang.loc[ma, "gtgd_60"] if ma in kho.bang.index else 0.0, "ty", "loc_hien_tai.csv")
        ly_do = "bị chặn bởi kiểm tra chất lượng" if ma in kho.ma_bi_chan else (
            kho.bang.loc[ma, "ly_do_loai"] if ma in kho.bang.index and isinstance(kho.bang.loc[ma, "ly_do_loai"], str) and kho.bang.loc[ma, "ly_do_loai"]
            else "không đủ dữ liệu cho mục này")
        khoi.append(_khoi(f"{_ten(kho, ma)}: chưa đủ số liệu cho '{y['y_dinh']}'", f"Không tính {y['y_dinh']} cho {ma}: {ly_do}.",
                          [f"{so_thang} tháng có lợi suất", f"GTGD bình quân 60 phiên {gt}"],
                          f"CAPM/rủi ro cần ≥ {kho.ch['capm']['so_thang_toi_thieu']} tháng; F-Score/Buffett chỉ cho doanh nghiệp phi tài chính có BCTC.",
                          "Mã thưa dữ liệu vẫn tra cứu được giá ở tab Tra cứu mã nhưng không đủ để kết luận thống kê.",
                          "Thiếu dữ liệu không được điền bù.", "loi_suat_thang.parquet, loc_hien_tai.csv"))
    return "\n\n".join(khoi)


def tl_tong_quan(kho: Kho, y: dict, s: SoLieu) -> str:
    """Tổng quan một hoặc nhiều mã (có năm thì thêm lợi suất năm đó và BCTC năm đó)."""
    khoi = []
    for ma in y["ma"][:5]:
        b = kho.bang.loc[ma] if ma in kho.bang.index else None
        so = []
        if b is not None:
            so.append("GTGD bình quân 60 phiên " + s.them(f"{ma} gtgd_60", b["gtgd_60"], "ty", "loc_hien_tai.csv"))
            so.append("σ năm 36 tháng " + s.them(f"{ma} sigma_nam_36", b["sigma_nam_36"], "%", "loc_hien_tai.csv"))
        if ma in kho.capm.index:
            so.append("beta toàn kỳ " + s.them(f"{ma} beta", kho.capm.loc[ma, "beta"], "x2", "capm.csv"))
        if y.get("nam"):
            r = kho.ls[ma] if ma in kho.ls else pd.Series(dtype=float)
            r = r[r.index.year == y["nam"]].dropna()
            if len(r):
                so.append(f"lợi suất năm {y['nam']} " + s.them(f"{ma} ls {y['nam']}", float((1 + r).prod() - 1), "%", "loi_suat_thang.parquet"))
            f = kho.csn[(kho.csn["ma"] == ma) & (kho.csn["nam"] == y["nam"])]
            if len(f) and pd.notna(f["fscore_9"].iloc[0]):
                so.append(f"F-Score BCTC {y['nam']} " + s.them(f"{ma} fscore {y['nam']}", f["fscore_9"].iloc[0], "x1", "chi_so_nam.csv") + "/9")
        elif b is not None and pd.notna(b.get("fscore_9")):
            so.append("F-Score quy đổi " + s.them(f"{ma} fscore_9", b["fscore_9"], "x1", "loc_hien_tai.csv") + "/9")
        kn_ = kho.kn.loc[ma, "khuyen_nghi"] if ma in kho.kn.index else "chưa xếp (không giao dịch hoặc bị chặn)"
        if len(so) < 2:
            so.append("số tháng có lợi suất " + s.them(f"{ma} so thang", kho.ls[ma].notna().sum() if ma in kho.ls else 0, "so", "loi_suat_thang.parquet"))
        pv = kho.phan_vi("gtgd_60", ma)
        du = bool(b["du_dieu_kien"]) if b is not None else False
        khoi.append(_khoi(f"Tổng quan {_ten(kho, ma)}", f"{ma} {'thuộc' if du else 'KHÔNG thuộc'} nhóm đủ điều kiện phân tích; robot: {kn_}.",
                          so, f"Thanh khoản nằm ở phân vị {pv:.0f} trong nhóm đủ điều kiện (ngưỡng {kho.cfg['dieu_kien']['gtgd_toi_thieu'] / 1e9:g} tỷ); "
                          "beta đo rủi ro hệ thống (Sharpe, 1964), F-Score đo chất lượng BCTC (Piotroski, 2000)." if not np.isnan(pv) else
                          "Mã không có trong nhóm đủ điều kiện nên không so phân vị.",
                          "Dùng làm bức tranh ban đầu trước khi xem từng mục chi tiết ở tab Tra cứu mã.",
                          "Số liệu quá khứ; BCTC dùng theo độ trễ tháng 5.", "loc_hien_tai.csv, capm.csv, khuyen_nghi.csv"))
    return "\n\n".join(khoi)


def tl_thanh_khoan(kho: Kho, y: dict, s: SoLieu) -> str:
    khoi = []
    for ma in y["ma"][:5]:
        if ma not in kho.bang.index:
            continue
        b = kho.bang.loc[ma]
        gt = s.them(f"{ma} gtgd_60", b["gtgd_60"], "ty", "loc_hien_tai.csv")
        z = s.them(f"{ma} ty le thang 0", kho.rr.loc[ma, "ty_le_thang_ls_bang_0"] if ma in kho.rr.index else np.nan, "%", "rui_ro_sinh_loi.csv")
        nguong = kho.cfg["dieu_kien"]["gtgd_toi_thieu"]
        pv = kho.phan_vi("gtgd_60", ma)
        khoi.append(_khoi(f"Thanh khoản {_ten(kho, ma)}", f"{ma} {'đạt' if b['gtgd_60'] >= nguong else 'KHÔNG đạt'} ngưỡng thanh khoản.",
                          [f"GTGD bình quân 60 phiên {gt}", f"tỷ lệ tháng lợi suất bằng 0: {z}"],
                          f"So với ngưỡng {nguong / 1e9:g} tỷ đồng/phiên; phân vị {pv:.0f} trong nhóm đủ điều kiện. Mã kém thanh khoản chịu "
                          "trượt giá lớn (Chan, 2009).", "Thanh khoản thấp thì khó mua/bán đúng giá, beta và độ lệch chuẩn bị thấp giả tạo.",
                          "Nguồn không có sổ lệnh nên không có dư mua/dư bán thật.", "loc_hien_tai.csv, rui_ro_sinh_loi.csv"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "thanh_khoan")


def tl_rui_ro(kho: Kho, y: dict, s: SoLieu) -> str:
    khoi = []
    vni = kho.rr.loc["VNINDEX"] if "VNINDEX" in kho.rr.index else None
    for ma in y["ma"][:5]:
        if ma not in kho.rr.index:
            continue
        r = kho.rr.loc[ma]
        sd = s.them(f"{ma} do_lech_nam", r["do_lech_nam"], "%", "rui_ro_sinh_loi.csv")
        v1 = s.them(f"{ma} var95_lich_su", r["var95_lich_su"], "%", "rui_ro_sinh_loi.csv")
        v2 = s.them(f"{ma} var95_tham_so", r["var95_tham_so"], "%", "rui_ro_sinh_loi.csv")
        mdd = s.them(f"{ma} sut_giam_toi_da", r["sut_giam_toi_da"], "%", "rui_ro_sinh_loi.csv")
        so_vni = s.them("VN-Index do_lech_nam", vni["do_lech_nam"], "%", "rui_ro_sinh_loi.csv") if vni is not None else "?"
        pv = kho.phan_vi("sigma_nam_36", ma)
        khoi.append(_khoi(f"Rủi ro {_ten(kho, ma)}", f"{ma} {'rủi ro hơn' if r['do_lech_nam'] > (vni['do_lech_nam'] if vni is not None else 0) else 'ít rủi ro hơn'} VN-Index (độ lệch chuẩn năm {so_vni}).",
                          [f"độ lệch chuẩn năm {sd}", f"VaR 95% tháng lịch sử {v1}, tham số {v2}", f"sụt giảm lớn nhất {mdd}"],
                          f"σ 36 tháng nằm phân vị {pv:.0f} trong nhóm đủ điều kiện; VaR tham số = −(μ − 1,645σ) giả định phân phối chuẩn, "
                          "VaR lịch sử không giả định (Markowitz, 1952 đo rủi ro bằng σ).",
                          f"Khoảng 1 tháng trong 20 có thể lỗ hơn {v1}; người mua ở đỉnh từng lỗ tới {mdd}.",
                          "Tính trên lợi suất tháng toàn kỳ; đuôi phân phối thực thường dày hơn chuẩn.", "rui_ro_sinh_loi.csv"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "rui_ro")


def tl_ky_thuat(kho: Kho, y: dict, s: SoLieu) -> str:
    from loi.chi_so import bang_ky_thuat, dien_giai_ky_thuat
    khoi = []
    p = kho.ch["ky_thuat"]
    for ma in y["ma"][:3]:
        g = doc_gia(cac_ma=[ma])
        if len(g) < 60:
            continue
        k = bang_ky_thuat(g, p)
        r = k.dropna(subset=["rsi"]).iloc[-1]
        rsi = s.them(f"{ma} rsi", r["rsi"], "x1", "data/gia_ngay_*.parquet (chi_so.bang_ky_thuat)")
        ma50 = s.them(f"{ma} ma50", r[f"ma{p['ma_dai']}"], "dong", "data/gia_ngay_*.parquet (chi_so.bang_ky_thuat)")
        gia = s.them(f"{ma} gia", r["close"], "dong", "data/gia_ngay_*.parquet")
        ngay = k.dropna(subset=["rsi"]).index[-1].strftime("%d/%m/%Y")
        khoi.append(_khoi(f"Kỹ thuật {_ten(kho, ma)} (phiên {ngay})", " ".join(dien_giai_ky_thuat(k, p)[:2]),
                          [f"giá {gia}", f"MA{p['ma_dai']} {ma50}", f"RSI14 {rsi}"],
                          "RSI > 70 quá mua, < 30 quá bán; giá trên MA50 là xu hướng trung hạn tăng.",
                          "Chỉ dùng để chọn thời điểm, không thay phân tích cơ bản dài hạn.", "Chỉ báo kỹ thuật có nhiều tín hiệu sai.",
                          "loi/chi_so.bang_ky_thuat"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "ky_thuat")


def tl_capm(kho: Kho, y: dict, s: SoLieu) -> str:
    khoi = []
    for ma in y["ma"][:5]:
        if ma not in kho.capm.index:
            continue
        c = kho.capm.loc[ma]
        b = s.them(f"{ma} beta", c["beta"], "x2", "capm.csv")
        a = s.them(f"{ma} alpha_nam", c["alpha_nam"], "%", "capm.csv")
        p = s.them(f"{ma} p_alpha", c["p_alpha"], "p", "capm.csv")
        pbh = s.them(f"{ma} p_alpha_bh", c["p_alpha_bh"], "p", "capm.csv")
        r2 = s.them(f"{ma} r2", c["r2"], "x2", "capm.csv")
        pv = float(kho.capm["beta"].rank(pct=True)[ma] * 100)
        y_n = "có ý nghĩa" if c["alpha_co_y_nghia_bh"] else "KHÔNG có ý nghĩa"
        khoi.append(_khoi(f"CAPM {_ten(kho, ma)}", f"Beta {b}: {ma} {'nhạy hơn' if c['beta'] > 1 else 'ít nhạy hơn'} thị trường; alpha {y_n} thống kê sau hiệu chỉnh BH.",
                          [f"beta {b}", f"alpha năm {a} (p thô {p}, p BH {pbh})", f"R² {r2}"],
                          f"Beta nằm phân vị {pv:.0f} trong {len(kho.capm)} mã hồi quy; sai số Newey-West (Newey & West, 1987); "
                          f"hiệu chỉnh Benjamini & Hochberg (1995) vì chạy {len(kho.capm)} hồi quy cùng lúc. R² là phần rủi ro hệ thống (Sharpe, 1964).",
                          f"Khi VN-Index tăng/giảm 1%, {ma} trung bình tăng/giảm khoảng {c['beta']:.2f}%; alpha quá khứ không bảo đảm tương lai.",
                          "CAPM một nhân tố; VN-Index là chỉ số giá không gồm cổ tức; Rf GIẢ ĐỊNH 4,86% (Fama & French, 1993 thêm nhân tố).",
                          "capm.csv"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "capm")


def _nam_bc(kho: Kho, ma: str, nam: int | None) -> int | None:
    """Năm BCTC cần xem: năm người dùng nói, nếu không thì năm đang được dùng ở tháng hiện tại."""
    if nam:
        return nam
    if ma in kho.bang.index and pd.notna(kho.bang.loc[ma, "nam_bctc"]):
        return int(kho.bang.loc[ma, "nam_bctc"])
    return None


def _tai_chinh(kho: Kho, ma: str, s: SoLieu, bo: str) -> str:
    """Trả lời khi hỏi F-Score/Buffett của doanh nghiệp tài chính (không áp dụng)."""
    t = s.them("số mã tài chính", kho.tt["chat_luong"]["so_ma_tai_chinh"], "so", "tom_tat.json")
    n = s.them("số quan sát F-Score", kho.tt["fscore"]["so_quan_sat"], "so", "tom_tat.json")
    return _khoi(f"{bo} {_ten(kho, ma)}", f"{ma} là doanh nghiệp tài chính: KHÔNG áp dụng {bo}.",
                 [f"{t} mã tài chính không chấm", f"{n} (mã, năm) phi tài chính được chấm F-Score"], kt.PHUONG_PHAP["ngan hang"],
                 "Đánh giá ngân hàng/chứng khoán/bảo hiểm cần chỉ tiêu riêng (nợ xấu, an toàn vốn...).",
                 "Ứng dụng chưa có bộ chỉ tiêu riêng cho doanh nghiệp tài chính.", "tom_tat.json")


def tl_fscore(kho: Kho, y: dict, s: SoLieu) -> str:
    from loi.chi_so import TIN_HIEU
    khoi = []
    for ma in y["ma"][:5]:
        if ma in kho.ds.index and kho.ds.loc[ma, "la_tai_chinh"]:
            khoi.append(_tai_chinh(kho, ma, s, "F-Score"))
            continue
        nam = _nam_bc(kho, ma, y.get("nam"))
        f = kho.csn[(kho.csn["ma"] == ma) & (kho.csn["nam"] == nam)]
        if f.empty or pd.isna(f["fscore_9"].iloc[0]):
            continue
        f = f.iloc[0]
        tin = [f"{TIN_HIEU[k].split(' (')[0]}: {'đạt' if f[k] == 1 else 'không đạt' if f[k] == 0 else 'không chấm được'}" for k in TIN_HIEU]
        d = s.them(f"{ma} fscore diem {nam}", f["diem"], "so", "chi_so_nam.csv")
        ntn = s.them(f"{ma} so_tin_hieu {nam}", f["so_tin_hieu"], "so", "chi_so_nam.csv")
        q = s.them(f"{ma} fscore_9 {nam}", f["fscore_9"], "x1", "chi_so_nam.csv")
        pv = float(kho.csn[kho.csn["nam"] == nam]["fscore_9"].rank(pct=True)[f.name] * 100)
        muc = "mạnh" if f["fscore_ty_le"] >= kho.ch["fscore"]["ty_le_manh"] - 1e-9 else "yếu" if f["fscore_ty_le"] <= kho.ch["fscore"]["ty_le_yeu"] + 1e-9 else "trung bình"
        khoi.append(_khoi(f"F-Score {_ten(kho, ma)} – BCTC {nam}", f"F-Score {q}/9: mức {muc}.",
                          [f"{d}/{ntn} tín hiệu đạt", f"quy đổi {q}/9"],
                          f"Phân vị {pv:.0f} trong các doanh nghiệp phi tài chính năm {nam}; yếu ≤ 2/9, mạnh ≥ 8/9 (Piotroski, 2000). Chi tiết: "
                          + "; ".join(tin) + ".", "Điểm cao nghĩa là BCTC năm đó cải thiện trên nhiều mặt; dùng làm bộ lọc chất lượng.",
                          "Kiểm chứng trên dữ liệu Việt Nam cho thấy F-Score phân tách lợi suất năm sau chưa nhất quán (xem tab Bộ lọc); "
                          "tín hiệu 'không phát hành' là XẤP XỈ.", "chi_so_nam.csv"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "fscore")


def tl_buffett(kho: Kho, y: dict, s: SoLieu) -> str:
    p = kho.ch["buffett"]
    khoi = []
    for ma in y["ma"][:5]:
        nam = _nam_bc(kho, ma, y.get("nam"))
        f = kho.csn[(kho.csn["ma"] == ma) & (kho.csn["nam"] == nam)]
        if ma in kho.ds.index and kho.ds.loc[ma, "la_tai_chinh"]:
            khoi.append(_tai_chinh(kho, ma, s, "Buffett"))
            continue
        if f.empty or pd.isna(f["roe_tb5"].iloc[0]):
            continue
        f = f.iloc[0]
        r1 = s.them(f"{ma} roe_tb5 {nam}", f["roe_tb5"], "%", "chi_so_nam.csv")
        r2 = s.them(f"{ma} roe_min5 {nam}", f["roe_min5"], "%", "chi_so_nam.csv")
        r3 = s.them(f"{ma} no_tren_ts {nam}", f["no_tren_ts"], "%", "chi_so_nam.csv")
        r4 = s.them(f"{ma} sigma_roa {nam}", f["sigma_roa"], "%", "chi_so_nam.csv")
        tv = s.them(f"trung vị sigma_roa {nam}", f["sigma_roa_trung_vi_nam"], "%", "chi_so_nam.csv")
        dat = int(f["so_tieu_chi_dat"])
        khoi.append(_khoi(f"Buffett {_ten(kho, ma)} – BCTC {nam}", f"{ma} đạt {dat}/4 tiêu chí Buffett{' (ĐẠT)' if dat == 4 else ''}.",
                          [f"ROE bình quân 5 năm {r1} (ngưỡng {p['roe_tb_toi_thieu']:.0%})", f"ROE thấp nhất {r2} (ngưỡng {p['roe_nam_toi_thieu']:.0%})",
                           f"nợ/tổng tài sản {r3} (tối đa {p['no_tren_tai_san_toi_da']:.0%})", f"σROA {r4} (trung vị năm {tv})"],
                          "Hagstrom (2013): Buffett chọn doanh nghiệp sinh lời cao, bền, ít nợ, lợi nhuận ổn định; ngưỡng mặc định nằm trong bảng căn cứ ở trang 0.",
                          "Đạt 4/4 là ứng viên chất lượng để xem tiếp định giá; chưa nói gì về giá đắt hay rẻ.",
                          "Thiếu con hào kinh tế và chất lượng ban lãnh đạo; cần đủ 5 năm BCTC liền.", "chi_so_nam.csv"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "buffett")


def tl_khuyen_nghi(kho: Kho, y: dict, s: SoLieu) -> str:
    from loi.khuyen_nghi import TEN_DK
    khoi = []
    m = kho.tt["robot"]["cong_tac_m"]
    for ma in y["ma"][:5]:
        if ma not in kho.kn.index:
            continue
        r = kho.kn.loc[ma]
        dk = "; ".join(f"{TEN_DK[k]}: {'không áp dụng' if pd.isna(r[k]) else ('ĐẠT' if str(r[k]) in ('True', '1', '1.0') else 'không đạt')}" for k in TEN_DK)
        gt = s.them(f"{ma} gtgd_60", r["gtgd_60"], "ty", "khuyen_nghi.csv")
        vn = s.them("VN-Index cuối tháng", m["vnindex"], "x2", "cong_tac_m.json")
        ma10 = s.them("MA10 tháng VN-Index", m["ma"], "x2", "cong_tac_m.json")
        so = [f"GTGD 60 phiên {gt}", f"VN-Index {vn} so với MA10 {ma10}"]
        if pd.notna(r["beta_36"]):
            so.append("beta 36T " + s.them(f"{ma} beta_36", r["beta_36"], "x2", "khuyen_nghi.csv"))
        khoi.append(_khoi(f"Khuyến nghị robot cho {_ten(kho, ma)}: {r['khuyen_nghi'].upper()}", f"{r['khuyen_nghi']} – {r['ly_do']}.", so,
                          f"Luật cố định: Mua = đạt (1), (6) và ≥ 3 trong (2)–(5); Tránh = không đạt (1) hoặc F-Score ≤ 2/9. Từng điều kiện: {dk}.",
                          "Robot cho biết mã thoả bao nhiêu tiêu chí chất lượng – rủi ro – xu hướng tại tháng hiện tại.", CANH_BAO, "khuyen_nghi.csv"))
    return "\n\n".join(khoi) or _thieu_ma(kho, s, "khuyen_nghi")


def tl_so_sanh(kho: Kho, y: dict, s: SoLieu) -> str:
    ds = [m for m in y["ma"] if m in kho.bang.index][:5]
    if len(ds) < 2:
        return tl_tong_quan(kho, y, s) if ds else _thieu_ma(kho, s, "so_sanh")
    rows = []
    for ma in ds:
        b = kho.bang.loc[ma]
        rows.append({"ma": ma, "beta": kho.capm.loc[ma, "beta"] if ma in kho.capm.index else np.nan,
                     "alpha_nam": kho.capm.loc[ma, "alpha_nam"] if ma in kho.capm.index else np.nan,
                     "sigma_nam_36": b["sigma_nam_36"], "fscore_9": b["fscore_9"], "dat_buffett": b["dat_buffett"],
                     "gtgd_60": b["gtgd_60"], "sharpe_36": b["sharpe_36"],
                     "khuyen_nghi": kho.kn.loc[ma, "khuyen_nghi"] if ma in kho.kn.index else "—"})
    t = pd.DataFrame(rows).set_index("ma")
    khia = y["khia_canh"] or ["capm", "rui_ro", "fscore", "khuyen_nghi"]
    so, vi = [], []
    if "capm" in khia:
        so += [f"beta {m} " + s.them(f"{m} beta", t.loc[m, "beta"], "x2", "capm.csv") for m in ds]
        vi.append(f"beta cao nhất {t['beta'].idxmax()}, thấp nhất {t['beta'].idxmin()} (Sharpe, 1964)")
    if "rui_ro" in khia:
        so += [f"σ năm {m} " + s.them(f"{m} sigma_nam_36", t.loc[m, "sigma_nam_36"], "%", "loc_hien_tai.csv") for m in ds]
        vi.append(f"biến động lớn nhất {t['sigma_nam_36'].idxmax()}")
    if "fscore" in khia or "buffett" in khia:
        so += [f"F-Score {m} (BCTC {int(kho.bang.loc[m, 'nam_bctc'])}) " + s.them(f"{m} fscore_9", t.loc[m, "fscore_9"], "x1", "loc_hien_tai.csv")
               + "/9" for m in ds if pd.notna(t.loc[m, "fscore_9"])]
        tc = [m for m in ds if kho.ds.loc[m, "la_tai_chinh"]]
        vi.append("F-Score cao hơn = BCTC cải thiện nhiều mặt hơn (Piotroski, 2000)" + (f"; {', '.join(tc)} là tài chính nên không chấm" if tc else ""))
    if "thanh_khoan" in khia:
        so += [f"GTGD {m} " + s.them(f"{m} gtgd_60", t.loc[m, "gtgd_60"], "ty", "loc_hien_tai.csv") for m in ds]
    if "khuyen_nghi" in khia:
        so += [f"{m}: {t.loc[m, 'khuyen_nghi']}" for m in ds]
        if y["vi_sao"]:
            for m in ds:
                if m in kho.kn.index:
                    vi.append(f"{m} {kho.kn.loc[m, 'khuyen_nghi']} vì {kho.kn.loc[m, 'ly_do']}")
    if len(s.ds) < 2:
        so += [f"Sharpe 36T {m} " + s.them(f"{m} sharpe_36", t.loc[m, "sharpe_36"], "x2", "loc_hien_tai.csv") for m in ds]
    return _khoi(f"So sánh {', '.join(ds)}", f"Khác biệt chính: {vi[0] if vi else 'xem bảng'}.", so, "; ".join(vi) + ".",
                 "Mã beta cao hợp người chịu được dao động; F-Score/Buffett cao là tín hiệu chất lượng; khuyến nghị tổng hợp 6 điều kiện.",
                 "So sánh trên số liệu quá khứ và tháng hiện tại; phân vị tính trong nhóm đủ điều kiện.", "capm.csv, loc_hien_tai.csv, khuyen_nghi.csv")


COT_XEP = [("sharpe", "sharpe_36", "x2"), ("roe", "roe_tb5", "%"), ("beta", "beta_36", "x2"), ("f-score", "fscore_9", "x1"),
           ("fscore", "fscore_9", "x1"), ("thanh khoan", "gtgd_60", "ty"), ("dong luong", "dong_luong_12_1", "%"),
           ("bien dong", "sigma_nam_36", "%"), ("rui ro", "sigma_nam_36", "%"), ("alpha", "alpha_nam_36", "%"), ("no", "no_tren_ts", "%"),
           ("tang truong", "tang_truong_dt", "%"), ("sut giam", "sut_giam_36", "%")]


def tl_xep_hang(kho: Kho, y: dict, s: SoLieu) -> str:
    n = bo_dau(y["doan"])
    cot, kieu, ten = "diem_xep_hang", "x1", "điểm xếp hạng tổng hợp"
    for k, c, kk in COT_XEP:
        if re.search(rf"\b{k}", n):
            cot, kieu, ten = c, kk, k
            break
    thap = any(w in n for w in ["thap nhat", "nho nhat", "it nhat"])
    so_ma = y.get("so_ma") or 5
    nhom = kho.du_dk().dropna(subset=[cot])
    x = nhom.sort_values(cot, ascending=thap).head(so_ma)
    so = [f"{m} " + s.them(f"{m} {cot}", v, kieu, "loc_hien_tai.csv") for m, v in zip(x["ma"], x[cot])]
    tong = s.them("số mã có chỉ tiêu", len(nhom), "so", "loc_hien_tai.csv")
    return _khoi(f"Top {so_ma} theo {ten} ({'thấp' if thap else 'cao'} nhất)", f"Đứng đầu: {', '.join(x['ma'])}.", so,
                 f"Xếp trong {tong} mã đủ điều kiện có số liệu, tháng {kho.tt['loc']['thang']}. Điểm tổng hợp = trung bình phân vị các chỉ số đang bật.",
                 "Danh sách để xem tiếp, chưa phải danh mục: còn cần tối ưu tỷ trọng và kiểm thử.",
                 "Xếp theo một chỉ tiêu dễ chọn nhầm mã cực đoan; chỉ tiêu quá khứ không bảo đảm tương lai.", "loc_hien_tai.csv")


def _cfg_tu_nguong(kho: Kho, nguong: dict, so_ma: int | None) -> dict:
    """Cấu hình mặc định + ngưỡng người dùng nói (bật chỉ số tương ứng)."""
    cfg = json.loads(json.dumps(kho.cfg))
    for cid, (huong, v) in nguong.items():
        c = kho.so_dk[cid]
        cfg["chi_so"][cid]["bat"] = True
        if c["huong"] == "khoang":
            cfg["chi_so"][cid]["gia_tri"] = [-99.0, v] if huong == "<=" else [v, 99.0]
        else:
            cfg["chi_so"][cid]["gia_tri"] = v
        if cid == "thanh_khoan":
            cfg["dieu_kien"]["gtgd_toi_thieu"] = v * c["he_so"]
    if so_ma:
        cfg["so_ma"] = int(so_ma)
    return cfg


def tl_loc(kho: Kho, y: dict, s: SoLieu, ngu_canh: dict) -> str:
    cfg = _cfg_tu_nguong(kho, y["nguong"], y.get("so_ma"))
    kq = loc.chay_bo_loc(kho.bang.reset_index(drop=True), kho.ch, cfg, kho.ma_bi_chan)
    dat = kq["bang"][kq["bang"]["dat_tat_ca"]]
    ngu_canh["ds_loc"] = kq["top"]["ma"].tolist()
    nguong = ", ".join(f"{kho.so_dk[c]['ten']} {h} {v:g}{kho.so_dk[c]['don_vi']}" for c, (h, v) in y["nguong"].items()) or "ngưỡng mặc định"
    du = s.them("số mã đủ điều kiện", int(kq["bang"]["du_dieu_kien"].sum()), "so", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")
    so_dat = s.them("số mã đạt", len(dat), "so", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")
    pheu = "; ".join(f"{r.buoc}: {r.so_ma_con_lai}" for r in kq["pheu"].itertuples())
    return _khoi(f"Lọc với {nguong}", f"{so_dat} mã đạt mọi chỉ số đang bật; N mã đứng đầu: {', '.join(ngu_canh['ds_loc']) or 'không có'}.",
                 [f"{du} mã đủ điều kiện", f"{so_dat} mã đạt"], f"Phễu lọc: {pheu}. Ngưỡng người dùng nói được áp đúng, không bị cắt; "
                 "các chỉ số mặc định khác (Buffett, F-Score > 2/9) vẫn bật.", "Danh sách này dùng tiếp để xây danh mục ở ý sau (nếu có).",
                 "Thử nhiều ngưỡng trên cùng dữ liệu là đào bới dữ liệu: kết quả không còn là ngoài mẫu thật.", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")


def tl_neu_thi(kho: Kho, y: dict, s: SoLieu, ngu_canh: dict) -> str:
    if not y["nguong"] and not y.get("so_ma"):
        return tl_loc(kho, y, s, ngu_canh)
    goc = loc.chay_bo_loc(kho.bang.reset_index(drop=True), kho.ch, kho.cfg, kho.ma_bi_chan)
    moi = loc.chay_bo_loc(kho.bang.reset_index(drop=True), kho.ch, _cfg_tu_nguong(kho, y["nguong"], y.get("so_ma")), kho.ma_bi_chan)
    a = s.them("đủ điều kiện mặc định", int(goc["bang"]["du_dieu_kien"].sum()), "so", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")
    b = s.them("đủ điều kiện sau khi đổi", int(moi["bang"]["du_dieu_kien"].sum()), "so", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")
    c = s.them("đạt mặc định", int(goc["bang"]["dat_tat_ca"].sum()), "so", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")
    d = s.them("đạt sau khi đổi", int(moi["bang"]["dat_tat_ca"].sum()), "so", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")
    them = sorted(set(moi["top"]["ma"]) - set(goc["top"]["ma"]))
    bot = sorted(set(goc["top"]["ma"]) - set(moi["top"]["ma"]))
    ngu_canh["ds_loc"] = moi["top"]["ma"].tolist()
    return _khoi("Nếu đổi tham số", f"Nhóm đủ điều kiện {a} → {b} mã; số mã đạt bộ lọc {c} → {d}.",
                 [f"đủ điều kiện {a} → {b}", f"đạt bộ lọc {c} → {d}"],
                 f"Danh sách N mã đứng đầu thêm: {', '.join(them) or 'không'}; bớt: {', '.join(bot) or 'không'}. Nới ngưỡng thì nhiều mã hơn "
                 "nhưng chất lượng trung bình giảm.", "Giúp thấy kết quả nhạy với ngưỡng thế nào trước khi chọn cấu hình.",
                 "Chọn cấu hình đẹp nhất sau nhiều lần thử trên cùng dữ liệu không còn là kiểm thử ngoài mẫu.", "loc_hien_tai.csv (loc.chay_bo_loc với ngưỡng trong câu hỏi)")


def tl_danh_muc(kho: Kho, y: dict, s: SoLieu, ngu_canh: dict) -> str:
    p = kho.ch["danh_muc"]
    ds = [m for m in y["ma"] if m in kho.ls.columns] or ngu_canh.get("ds_loc") or kho.tt["danh_muc"]["danh_sach"]
    canh = dm.kiem_rang_buoc(len(ds), p["san"], p["tran"])
    if canh:
        n = s.them("số mã", len(ds), "so", "danh sách")
        t = s.them("trần", p["tran"], "%", "cau_hinh.yaml")
        return _khoi("Chưa xây được danh mục", canh, [f"{n} mã", f"trần {t}"], "Ràng buộc sàn × N ≤ 1 ≤ trần × N phải thoả.",
                     "Đổi N, sàn hoặc trần rồi hỏi lại.", "Ràng buộc do người dùng đặt.", "cau_hinh.yaml (danh_muc.kiem_rang_buoc)")
    kq = dm.xay_danh_muc(kho.ls[ds], kho.ls["VNINDEX"], kho.ch["rf"]["nam"], p)
    w = kq["ty_trong"][p["muc_tieu"]]
    von = y.get("von") or p["von_dau_tu"]
    g = doc_gia(cac_ma=ds).sort_values("ngay").groupby("ma").last()
    lenh, tien = dm.quy_doi_lo(w, g["close"].reindex(w.index), von, p["lo"])
    ngu_canh["danh_muc"] = {"ds": ds, "w": w.to_dict()}
    hs = kq["hieu_suat"].loc[p["muc_tieu"]]
    so = [f"{m} " + s.them(f"ty trong {m}", v, "%", "loi_suat_thang.parquet (danh_muc.xay_danh_muc)") + f" ({int(lenh.loc[m, 'so_cp']):,} cp)" for m, v in w.sort_values(ascending=False).items()]
    so.append("Sharpe kỳ vọng " + s.them("sharpe ky vong", hs["sharpe"], "x2", "loi_suat_thang.parquet (danh_muc.xay_danh_muc)"))
    so.append("tiền mặt còn lại " + s.them("tien mat", tien, "dong", "loi_suat_thang.parquet (danh_muc.quy_doi_lo, giá cuối data/gia_ngay)"))
    return _khoi(f"Danh mục {p['muc_tieu']} – vốn {von / 1e9:g} tỷ đồng", f"Phân bổ {len(ds)} mã, tỷ trọng lớn nhất {w.idxmax()}.", so,
                 f"μ thu hẹp λ = {p['lambda_thu_hep']} về CAPM, Σ Ledoit-Wolf (Michaud, 1989; Ledoit & Wolf, 2004), tối ưu Markowitz (1952) "
                 f"với sàn {p['san']:.0%}, trần {p['tran']:.0%}; giá đóng cửa ngày {g['ngay'].max():%d/%m/%Y}, lô {p['lo']}.",
                 "Số cổ phiếu là lệnh tham khảo theo lô 100, chưa tính phí.", "Lợi suất kỳ vọng ước từ quá khứ rất nhiễu; " + CANH_BAO,
                 "danh_muc.xay_danh_muc, danh_muc.quy_doi_lo")


def tl_giai_thich_ty_trong(kho: Kho, y: dict, s: SoLieu, ngu_canh: dict) -> str:
    p = kho.ch["danh_muc"]
    if ngu_canh.get("danh_muc"):
        ds = ngu_canh["danh_muc"]["ds"]
        kq = dm.xay_danh_muc(kho.ls[ds], kho.ls["VNINDEX"], kho.ch["rf"]["nam"], p)
        gt = dm.giai_thich(kq["ty_trong"][p["muc_tieu"]], kq, kho.ch["rf"]["nam"], p["san"], p["tran"])
        nguon = "loi_suat_thang.parquet (danh_muc.giai_thich)"
    else:
        gt, nguon = kho.dm_gt, "danh_muc_giai_thich.csv"
    if gt.empty:
        return _thieu_ma(kho, s, "giai_thich_ty_trong")
    if y["ma"] and not set(y["ma"]) & set(gt.index):      # mã không có trong danh mục: nói mã đó đạt, không đạt điều kiện nào
        return tl_khuyen_nghi(kho, y, s)
    cac = [m for m in y["ma"] if m in gt.index] or gt["ty_trong"].sort_values(ascending=False).index[:3].tolist()
    khoi = []
    for m in cac[:3]:
        r = gt.loc[m]
        w = s.them(f"ty trong {m}", r["ty_trong"], "%", nguon)
        mu = s.them(f"mu {m}", r["mu_nam"], "%", nguon)
        rc = s.them(f"dong gop rui ro {m}", r["dong_gop_rui_ro"], "%", nguon)
        tq = s.them(f"tuong quan {m}", r["tuong_quan_phan_con_lai"], "x2", nguon)
        mu_tv = s.them("mu trung vi", gt["mu_nam"].median(), "%", nguon)
        cham = {"trần": f"đang CHẠM TRẦN {p['tran']:.0%}", "sàn": f"đang chạm sàn {p['san']:.0%}"}.get(r["rang_buoc_cham"], "không chạm ràng buộc")
        khoi.append(_khoi(f"Vì sao {m} được {w}", f"{m} {cham}; tỷ trọng do lợi suất kỳ vọng, tương quan và rủi ro quyết định.",
                          [f"lợi suất kỳ vọng {mu} (trung vị danh mục {mu_tv})", f"tương quan với phần còn lại {tq}", f"đóng góp rủi ro {rc}"],
                          f"Markowitz (1952): mã có lợi suất kỳ vọng cao hơn và tương quan thấp với các mã khác làm tăng Sharpe nên được nhiều tỷ trọng; "
                          f"Sharpe cận biên {r['sharpe_can_bien']:+.3f} (≈ 0 ở nghiệm tối ưu nếu không chạm ràng buộc).",
                          "Mã chạm trần nghĩa là tối ưu muốn nhiều hơn nữa nhưng bị chặn để giữ đa dạng hoá.",
                          "Tỷ trọng nhạy với sai số ước lượng (Michaud, 1989); xem độ ổn định bootstrap ở tab Danh mục.", nguon))
    return "\n\n".join(khoi)


def tl_kiem_thu(kho: Kho, y: dict, s: SoLieu) -> str:
    h = kho.kt_hq.set_index(["pha", "chien_luoc"])
    so, kl = [], []
    for pha in ["Học (≤ mốc cắt)", "Dữ liệu mới (> mốc cắt)", "Toàn kỳ"]:
        a = h.loc[(pha, "Cấu hình hiện tại")]
        v = h.loc[(pha, "VN-Index")]
        so.append(f"{pha}: CAGR " + s.them(f"cagr cau hinh {pha}", a["cagr"], "%", "kiem_thu_hieu_qua.csv") + " vs VN-Index "
                  + s.them(f"cagr vnindex {pha}", v["cagr"], "%", "kiem_thu_hieu_qua.csv"))
        kl.append(f"{pha.split(' (')[0]} {'thắng' if a['cagr'] > v['cagr'] else 'THUA'}")
    sg = kho.kt_sg[kho.kt_sg["chien_luoc"] == "Cấu hình hiện tại"]["suy_giam"].mean()
    so.append("suy giảm ngoài mẫu bình quân " + s.them("suy giam tb", sg, "x2", "kiem_thu_suy_giam.csv"))
    toan = h.loc[("Toàn kỳ", "Cấu hình hiện tại")]
    p_txt = f"p Newey-West của vượt trội tháng {toan['p_nw_vuot_troi']:.2f}" if pd.notna(toan.get("p_nw_vuot_troi")) else ""
    dn = pd.read_csv(KET_QUA / "do_nhay_nguong.csv", encoding="utf-8")
    th = dn[dn["nhom"] == "Tháng chọn lại mã"]["cagr_moi"]
    so.append("nếu chọn lại mã vào tháng khác tháng 5, CAGR dữ liệu mới từ " + s.them("cagr thap nhat theo thang", th.min(), "%", "do_nhay_nguong.csv")
              + " đến " + s.them("cagr cao nhat theo thang", th.max(), "%", "do_nhay_nguong.csv"))
    return _khoi("Kiểm thử walk-forward: cấu hình hiện tại vs VN-Index", "; ".join(kl) + ". Kết quả phụ thuộc nhiều vào việc chọn mã trong tháng 5.", so,
                 f"Tái cân bằng tháng 5, phí 0,3%, có công tắc M, chỉ dùng thông tin đã công bố; {p_txt}. Suy giảm ngoài mẫu > 0 nghĩa là tối ưu hứa nhiều hơn "
                 "làm được (Michaud, 1989; DeMiguel, Garlappi & Uppal, 2009).",
                 "Pha 'dữ liệu mới' quan trọng nhất vì không dùng để chọn tham số.",
                 "Số kỳ tái cân bằng ít nên sai số lớn; quá khứ không bảo đảm tương lai.", "kiem_thu_hieu_qua.csv")


def tl_du_bao(kho: Kho, y: dict, s: SoLieu) -> str:
    if not kho.du_bao:
        return tl_du_lieu(kho, y, s)
    m = kho.du_bao["mo_hinh"]
    a = s.them("RMSE test RF", m["random_forest"]["test"]["rmse"], "x3", "du_bao.json")
    b = s.them("RMSE test ngây thơ", m["ngay_tho"]["test"]["rmse"], "x3", "du_bao.json")
    r2 = s.them("R2 ngoài mẫu RF", m["random_forest"]["test"]["r2_so_voi_ngay_tho"], "x3", "du_bao.json")
    ic = s.them("IC RF", m["random_forest"]["ic_tb"], "x3", "du_bao.json")
    return _khoi("Mô hình dự báo lợi suất tháng", kho.du_bao["ket_luan"],
                 [f"RMSE test Random Forest {a} vs ngây thơ {b}", f"R² ngoài mẫu so với ngây thơ {r2}", f"IC hạng bình quân {ic}"],
                 f"Train tới {kho.du_bao['thang_train'][1]}, test từ {kho.du_bao['thang_test'][0]}, cách 1 tháng; Gu, Kelly & Xiu (2020) cho thấy "
                 "cải thiện ngoài mẫu thường nhỏ.", "Dự báo chỉ để tham khảo, không vào robot khi không thắng ngây thơ.",
                 "Đặc trưng đơn giản; lợi suất tháng rất nhiễu.", "du_bao.json")


def tl_kiem_chung(kho: Kho, y: dict, s: SoLieu) -> str:
    g = kho.kc_f.loc["Gộp"]
    a = s.them("Spearman F-Score", g.get("spearman"), "x3", "kiem_chung_fscore.csv")
    b = s.them("chênh cao − thấp", g.get("chenh_cao_thap"), "%", "kiem_chung_fscore.csv")
    p = s.them("p Welch", g.get("p_welch"), "p", "kiem_chung_fscore.csv")
    n = s.them("số quan sát", g["so_qs"], "so", "kiem_chung_fscore.csv")
    tt = kho.tt["kiem_chung_fscore"]
    return _khoi("Kiểm chứng F-Score bằng lợi suất năm sau", f"F-Score {'phân tách' if (g.get('p_welch', 1) < 0.05 and g.get('chenh_cao_thap', 0) > 0) else 'KHÔNG phân tách nhất quán'} lợi suất năm sau.",
                 [f"{n} quan sát", f"Spearman {a}", f"nhóm cao − thấp {b} (p {p})"],
                 f"Nhóm cao hơn nhóm thấp ở {tt['so_nam_cao_hon_thap']}/{tt['so_nam']} năm; Piotroski (2000) tìm thấy phân tách ở Mỹ, "
                 "kết quả Việt Nam có thể khác.", "Kết quả xấu vẫn được công bố; F-Score chỉ là một trong nhiều tiêu chí.",
                 "Mỗi năm chỉ có vài chục quan sát nhóm cao/thấp.", "kiem_chung_fscore.csv")


def tl_dinh_gia(kho: Kho, y: dict, s: SoLieu) -> str:
    f = kho.fcff
    a = s.them("giá/cp từ FCFF", f["gia_moi_cp_tu_fcff"], "so", "fcff_fcfe_minh_hoa.json")
    b = s.them("giá/cp từ FCFE", f["gia_moi_cp_tu_fcfe"], "so", "fcff_fcfe_minh_hoa.json")
    c = s.them("tỷ trọng giá trị cuối kỳ", f["ty_trong_cuoi_ky_fcff"], "%", "fcff_fcfe_minh_hoa.json")
    return _khoi("Định giá FCFF/FCFE – Công ty ABC (MINH HOẠ)", "Hai cách cho giá trị mỗi cổ phiếu khác nhau vì giả định khác nhau.",
                 [f"FCFF: {a} đồng/cp (MINH HOẠ)", f"FCFE: {b} đồng/cp (MINH HOẠ)", f"giá trị cuối kỳ chiếm {c}"],
                 "FCFF chiết khấu WACC ra giá trị doanh nghiệp rồi trừ nợ ròng; FCFE chiết khấu re = Rf + β·phần bù (Sharpe, 1964).",
                 "Cho thấy định giá rất nhạy với g và r (xem bảng độ nhạy).", "Số liệu GIẢ ĐỊNH, không dùng để khuyến nghị.",
                 "fcff_fcfe_minh_hoa.json")


def tl_thi_truong(kho: Kho, y: dict, s: SoLieu) -> str:
    m = kho.tt["robot"]["cong_tac_m"]
    a = s.them("VN-Index", m["vnindex"], "x2", "cong_tac_m.json")
    b = s.them("MA10", m["ma"], "x2", "cong_tac_m.json")
    c = s.them("σ năm VN-Index", kho.tt["vnindex"]["do_lech_nam"], "%", "tom_tat.json")
    return _khoi("Thị trường hiện tại", f"Công tắc M {'BẬT' if m['bat'] else 'TẮT'}: VN-Index {'trên' if m['bat'] else 'dưới'} MA10 tháng.",
                 [f"VN-Index cuối tháng {m['thang_du_lieu']}: {a} điểm", f"MA10 tháng {b}", f"σ năm toàn kỳ {c}"],
                 "Điều kiện (6) của robot: chỉ Mua khi thị trường trong xu hướng tăng trung hạn.",
                 "Công tắc tắt thì không mua mới dù mã tốt; mã đang giữ vẫn giữ.", "MA10 tháng phản ứng chậm ở điểm đảo chiều.", "cong_tac_m.json")


def tl_du_lieu(kho: Kho, y: dict, s: SoLieu) -> str:
    ms = kho.meta["so_ma_theo_san"]
    so = [f"{san}: " + s.them(f"so ma {san}", v["tong"], "so", "data/metadata.json") + " mã" for san, v in ms.items()]
    so.append("bị chặn chất lượng " + s.them("ma bi chan", kho.tt["chat_luong"]["so_ma_bi_chan"], "so", "tom_tat.json") + " mã")
    so.append("đủ điều kiện " + s.them("du dieu kien", len(kho.du_dk()), "so", "loc_hien_tai.csv") + " mã")
    return _khoi("Dữ liệu", f"Phủ toàn bộ mã HOSE, HNX, UPCoM nguồn cung cấp; tải lúc {kho.meta.get('thoi_diem_tai')}, giá tới {kho.tt['thong_tin']['ngay_du_lieu_cuoi']}.",
                 so, f"Nguồn: {kho.meta.get('nguon_tom_tat')}. Giá đã điều chỉnh; kiểm chất lượng trước mọi tính toán. " + kt.PHUONG_PHAP["toan bo ma"],
                 "Số liệu truy ngược được về data/ và metadata.json (có mã băm SHA256).", kho.ch["du_an"]["dieu_kien_du_lieu"], "data/metadata.json")


def tl_gioi_han(kho: Kho, y: dict, s: SoLieu) -> str:
    a = s.them("Rf", kho.ch["rf"]["nam"], "%", "cau_hinh.yaml")
    b = s.them("phí", kho.ch["kiem_thu"]["phi"], "%", "cau_hinh.yaml")
    c = s.them("alpha BH", kho.tt["capm"]["so_alpha_y_nghia_bh"], "so", "tom_tat.json")
    return _khoi("Giới hạn của ứng dụng", "Đây là công cụ học thuật trên dữ liệu quá khứ.",
                 [f"Rf GIẢ ĐỊNH {a}", f"phí giả định {b}", f"số mã alpha có ý nghĩa sau BH: {c}"], " ".join(kt.GIOI_HAN),
                 "Dùng để hiểu quy trình và kiểm chứng ý tưởng, không thay tư vấn cá nhân.", CANH_BAO, "cau_hinh.yaml, tom_tat.json")


def tl_phuong_phap(kho: Kho, y: dict, s: SoLieu) -> str:
    n = bo_dau(y["doan"])
    khoa = [k for k in kt.PHUONG_PHAP if k in n or (k == "ngan hang" and ("ngan hang" in n or "tai chinh" in n))] or ["markowitz", "ledoit", "thu hep"]
    dmt = kho.tt["danh_muc"]
    so = []
    if "ledoit" in khoa and "so_dieu_kien_lw" in dmt:
        so.append("số điều kiện Σ Ledoit-Wolf " + s.them("cond LW", dmt["so_dieu_kien_lw"], "x1", "tom_tat.json")
                  + " vs mẫu " + s.them("cond mau", dmt["so_dieu_kien_mau"], "x1", "tom_tat.json"))
    if "thu hep" in khoa and "ty_le_se_tren_mu_trung_vi" in dmt:
        so.append("sai số chuẩn μ / μ (trung vị) " + s.them("se/mu", dmt["ty_le_se_tren_mu_trung_vi"], "x2", "tom_tat.json"))
    if "benjamini" in khoa or "newey" in khoa:
        so.append("alpha có ý nghĩa thô " + s.them("alpha tho", kho.tt["capm"]["so_alpha_y_nghia_tho"], "so", "tom_tat.json")
                  + ", sau BH " + s.them("alpha bh", kho.tt["capm"]["so_alpha_y_nghia_bh"], "so", "tom_tat.json"))
    if "1/n" in khoa:
        h = kho.kt_hq.set_index(["pha", "chien_luoc"])
        so.append("CAGR toàn kỳ Lọc + Chia đều " + s.them("cagr 1/N", h.loc[("Toàn kỳ", "Lọc + Chia đều"), "cagr"], "%", "kiem_thu_hieu_qua.csv")
                  + " vs Lọc + Sharpe cao nhất " + s.them("cagr sharpe", h.loc[("Toàn kỳ", "Lọc + Sharpe cao nhất"), "cagr"], "%", "kiem_thu_hieu_qua.csv"))
    if "ngan hang" in khoa or "toan bo ma" in khoa:
        so.append("mã tài chính " + s.them("ma tai chinh", kho.tt["chat_luong"]["so_ma_tai_chinh"], "so", "tom_tat.json"))
    if "thang 5" in khoa:
        so.append("tháng công bố " + s.them("thang cong bo", kho.ch["fscore"]["thang_cong_bo"], "so", "cau_hinh.yaml"))
    while len(so) < 2:
        so.append("số mã đủ điều kiện " + s.them("du dieu kien", len(kho.du_dk()), "so", "loc_hien_tai.csv")) if not so else \
            so.append("số chỉ số trong sổ đăng ký " + s.them("so chi so", len(kho.so_dk), "so", "cau_hinh.yaml"))
    return _khoi("Phương pháp và lý do", "Mỗi lựa chọn đều có cơ sở lý thuyết và số liệu kiểm chứng.", so,
                 " ".join(kt.PHUONG_PHAP[k] for k in khoa), "Giúp hiểu vì sao kết quả như vậy và khi nào không nên tin.",
                 "Lý thuyết dựa trên thị trường phát triển; thị trường Việt Nam có thể khác.", "tom_tat.json, kien_thuc.py")


def tl_thuat_ngu(kho: Kho, y: dict, s: SoLieu) -> str:
    n = bo_dau(y["doan"])
    khoa = next((k for k in kt.THUAT_NGU if bo_dau(k) in n), None) or ("beta" if "beta" in n else "sharpe")
    ten, dn = kt.THUAT_NGU[khoa]
    vd = {"beta": ("beta trung vị", kho.tt["capm"]["beta_trung_vi"], "x2"), "alpha": ("số alpha ý nghĩa sau BH", kho.tt["capm"]["so_alpha_y_nghia_bh"], "so"),
          "var": ("VaR95 lịch sử VN-Index", kho.tt["vnindex"]["var95_lich_su"], "%"), "sut giam": ("sụt giảm lớn nhất VN-Index", kho.tt["vnindex"]["sut_giam_toi_da"], "%")}
    so = []
    if khoa in vd:
        so.append(vd[khoa][0] + " " + s.them(vd[khoa][0], vd[khoa][1], vd[khoa][2], "tom_tat.json"))
    so.append("σ năm VN-Index " + s.them("sigma vnindex", kho.tt["vnindex"]["do_lech_nam"], "%", "tom_tat.json"))
    so.append("lợi suất bình quân năm VN-Index " + s.them("tb nam vnindex", kho.tt["vnindex"]["tb_nam"], "%", "tom_tat.json"))
    return _khoi(f"Thuật ngữ: {ten}", dn, so, "Định nghĩa theo tài liệu gốc được trích; ví dụ bằng dữ liệu thật của VN-Index/toàn bộ mã.",
                 "Hiểu thuật ngữ để đọc đúng các bảng trên web.", "Ví dụ là số quá khứ.", "kien_thuc.py, tom_tat.json")


def tl_huong_dan(kho: Kho, y: dict, s: SoLieu) -> str:
    a = s.them("so chi so", len(kho.so_dk), "so", "cau_hinh.yaml")
    b = s.them("du dieu kien", len(kho.du_dk()), "so", "loc_hien_tai.csv")
    return _khoi("Hướng dẫn dùng web 3 bước", "Lọc → Danh mục → Kiểm thử.", [f"{a} chỉ số sàng lọc điều chỉnh được", f"{b} mã đủ điều kiện hiện tại"],
                 " ".join(kt.HUONG_DAN), "Mọi ngưỡng là ô nhập số tự do; đổi là kết quả cập nhật ngay.", CANH_BAO, "cau_hinh.yaml")


def tl_ngan_han(kho: Kho, y: dict, s: SoLieu) -> str:
    """Hỏi mua để lãi nhanh, lướt sóng, dùng đòn bẩy: nói thẳng ứng dụng không làm việc này và vì sao."""
    a = s.them("IC RF", kho.du_bao["mo_hinh"]["random_forest"]["ic_tb"], "x3", "du_bao.json")
    b = s.them("p Welch F-Score", kho.kc_f.loc["Gộp"].get("p_welch"), "p", "kiem_chung_fscore.csv")
    m = kho.tt["robot"]["cong_tac_m"]
    return _khoi("Ngoài phạm vi: giao dịch ngắn hạn", "VN-Advisor không gợi ý mã để lãi nhanh, lướt sóng hay dùng đòn bẩy, nên không có mã nào để trả lời câu này.",
                 [f"mô hình dự báo lợi suất một tháng của nhóm có IC {a} (gần 0, tức gần như không dự báo được)", f"F-Score không tách được lợi suất năm sau, p = {b}"],
                 "Mọi bộ lọc ở đây dùng báo cáo tài chính năm và giữ mã 12 tháng; không có tín hiệu nào được kiểm thử cho kỳ hạn vài ngày hay vài tuần.",
                 f"Nếu muốn nắm giữ từ một năm, hãy hỏi 'Danh mục hiện tại gồm những mã nào?'. Công tắc M hiện {'BẬT' if m['bat'] else 'TẮT, nghĩa là chưa mua mới'}.",
                 CANH_BAO, "du_bao.json, kiem_chung_fscore.csv")


def tl_khong_lien_quan(kho: Kho, y: dict, s: SoLieu) -> str:
    """Câu không thuộc nội dung ứng dụng."""
    a = s.them("số mã", len(kho.ds), "so", "danh_sach_ma.csv")
    b = s.them("đủ điều kiện", len(kho.du_dk()), "so", "loc_hien_tai.csv")
    return _khoi("Ngoài phạm vi: không thuộc nội dung ứng dụng", "Trợ lý chỉ trả lời về cổ phiếu trên HOSE, HNX, UPCoM và kết quả tính của VN-Advisor.",
                 [f"dữ liệu có {a} mã", f"{b} mã đủ điều kiện phân tích"], "Trợ lý chạy bằng luật và chỉ đọc số đã tính, không phải chatbot trò chuyện.",
                 "Có thể hỏi: " + " | ".join(kt.CAU_MAU[:3]), CANH_BAO, "danh_sach_ma.csv, loc_hien_tai.csv")


TRA_LOI = {"ngan_han": tl_ngan_han, "khong_lien_quan": tl_khong_lien_quan, "tong_quan": tl_tong_quan, "thanh_khoan": tl_thanh_khoan, "rui_ro": tl_rui_ro, "ky_thuat": tl_ky_thuat, "capm": tl_capm,
           "fscore": tl_fscore, "buffett": tl_buffett, "khuyen_nghi": tl_khuyen_nghi, "so_sanh": tl_so_sanh, "xep_hang": tl_xep_hang,
           "kiem_thu": tl_kiem_thu, "du_bao": tl_du_bao, "kiem_chung": tl_kiem_chung, "dinh_gia": tl_dinh_gia,
           "thi_truong": tl_thi_truong, "du_lieu": tl_du_lieu, "gioi_han": tl_gioi_han, "phuong_phap": tl_phuong_phap,
           "thuat_ngu": tl_thuat_ngu, "huong_dan": tl_huong_dan}
CAN_NGU_CANH = {"loc": tl_loc, "neu_thi": tl_neu_thi, "danh_muc": tl_danh_muc, "giai_thich_ty_trong": tl_giai_thich_ty_trong}


def tra_loi(cau: str, kho: Kho, ngu_canh: dict | None = None) -> dict:
    """Trả lời câu hỏi. ngu_canh (dict) được cập nhật để nhớ mã, ý định, kết quả lọc/danh mục cho câu sau."""
    ngu_canh = ngu_canh if ngu_canh is not None else {}
    h = hieu(cau, kho.cac_ma, kho.biet_danh, kho.so_dk, ngu_canh)
    s = SoLieu()
    if not h["y"]:
        a = s.them("số mã", len(kho.ds), "so", "danh_sach_ma.csv")
        b = s.them("đủ điều kiện", len(kho.du_dk()), "so", "loc_hien_tai.csv")
        van_ban = (f"Câu này không có mã cổ phiếu hay chủ đề mà trợ lý trả lời được. Trợ lý chỉ nói về {a} mã trên HOSE, HNX, UPCoM "
                   f"({b} mã đủ điều kiện phân tích) và kết quả tính của ứng dụng; không gợi ý giao dịch ngắn hạn, không trò chuyện ngoài chủ đề. "
                   "Có thể thử: " + " | ".join(kt.CAU_MAU[:3]))
        return {"hieu": h, "van_ban": van_ban, "so_lieu": s.ds, "ham": []}
    phan, ham = [], []
    for i, y in enumerate(h["y"], 1):
        if y["y_dinh"] in CAN_NGU_CANH:
            k = CAN_NGU_CANH[y["y_dinh"]](kho, y, s, ngu_canh)
        elif y["y_dinh"] in kt.CAN_MA and not y["ma"]:
            k = _thieu_ma(kho, s, y["y_dinh"])
        else:
            truoc = len(s.ds)
            k = TRA_LOI[y["y_dinh"]](kho, y, s)
            if y["ma"] and (len(s.ds) - truoc < 2 or "Bot chưa nhận ra mã" in k):
                del s.ds[truoc:]          # bỏ số của câu trả lời bị thay, chỉ giữ số thực sự hiển thị
                k = _khong_du_lieu(kho, s, y)
        ham.append(f"tl_{y['y_dinh']}")
        phan.append((f"{i}. " if len(h["y"]) > 1 else "") + k)
    ngu_canh["ma"] = h["ma"] or ngu_canh.get("ma", [])
    ngu_canh["y_dinh"] = h["y"][-1]["y_dinh"]
    ngu_canh["khia_canh"] = h["y"][-1]["khia_canh"]
    van_ban = "\n\n".join(phan)
    if len(h["y"]) > 1:
        van_ban += f"\n\n**Tóm tắt chung:** đã trả lời {len(h['y'])} ý ({', '.join(y['y_dinh'] for y in h['y'])}) cho mã {', '.join(h['ma']) or '—'}."
    return {"hieu": h, "van_ban": van_ban, "so_lieu": s.ds, "ham": ham}


def mo_ta_hieu(kq: dict) -> str:
    """Khối 'Bot đã hiểu câu hỏi thế nào'."""
    dong = []
    for i, y in enumerate(kq["hieu"]["y"], 1):
        ng = ", ".join(f"{c} {h} {v:g}" for c, (h, v) in y["nguong"].items()) or "—"
        dong.append(f"Ý {i}: ý định **{y['y_dinh']}**" + (f" (khía cạnh: {', '.join(y['khia_canh'])})" if y["khia_canh"] else "")
                    + f"; mã: {', '.join(y['ma']) or '—'}" + (" (kế thừa)" if y.get("ma_ke_thua") else "")
                    + f"; năm: {y['nam'] or '—'}; ngưỡng: {ng}; hỏi vì sao: {'có' if y['vi_sao'] else 'không'}")
    dong.append("Hàm đã gọi: " + (", ".join(kq["ham"]) or "—"))
    return "\n".join(f"- {d}" for d in dong)
