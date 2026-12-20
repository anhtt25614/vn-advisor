"""Bộ chỉ số sàng lọc điều chỉnh được (sổ đăng ký trong cau_hinh.yaml), nhóm cổ phiếu đủ điều kiện, phễu lọc, xếp hạng.

Cấu hình lọc là một dict thuần (lưu/nạp JSON được):
  {"dieu_kien": {"san": [...], "gtgd_toi_thieu": đồng, "so_thang_toi_thieu": tháng},
   "chi_so": {id: {"bat": bool, "gia_tri": số hoặc [thấp, cao] (đơn vị nhập trên web), "trong_so": số}},
   "so_ma": N}
Giá trị người dùng nhập KHÔNG bị cắt; chỉ cảnh báo khi phi lý hoặc kết quả rỗng.
"""
import copy
import json

import numpy as np
import pandas as pd

from loi.du_lieu import ma_bam_dict


# ------------------------------------------------------------------ cấu hình
def so_dang_ky(ch: dict) -> list[dict]:
    """Danh sách chỉ số trong sổ đăng ký."""
    return ch["so_dang_ky_chi_so"]


def cau_hinh_mac_dinh(ch: dict) -> dict:
    """Cấu hình "mặc định giảng viên" từ cau_hinh.yaml."""
    dk = ch["dieu_kien_phan_tich"]
    return {"dieu_kien": {"san": list(dk["san"]), "gtgd_toi_thieu": float(dk["gtgd_toi_thieu"]),
                          "so_thang_toi_thieu": int(dk["so_thang_toi_thieu"])},
            "chi_so": {c["id"]: {"bat": bool(c["bat"]), "gia_tri": copy.deepcopy(c["mac_dinh"]), "trong_so": float(c["trong_so"])}
                       for c in so_dang_ky(ch)},
            "so_ma": int(ch["danh_muc"]["so_ma"])}


def cau_hinh_chien_luoc(ch: dict, ten: str) -> dict:
    """Cấu hình của một chiến lược mẫu (chỉ bật các chỉ số được liệt kê, với ngưỡng đã chốt)."""
    cfg = cau_hinh_mac_dinh(ch)
    mau = ch["chien_luoc_mau"][ten]
    for k, v in cfg["chi_so"].items():
        v["bat"] = k in mau
        if k in mau:
            v["gia_tri"] = mau[k]
    return cfg


def ma_bam_cau_hinh(cfg: dict) -> str:
    """Mã băm cấu hình đang dùng (hiện trên web để đối chiếu)."""
    return ma_bam_dict(cfg)


def sang_json(cfg: dict) -> str:
    """Cấu hình -> chuỗi JSON để tải về."""
    return json.dumps(cfg, ensure_ascii=False, indent=2)


def tu_json(chuoi: str, ch: dict) -> dict:
    """Nạp cấu hình JSON; khoá thiếu lấy theo mặc định, khoá lạ bị bỏ qua."""
    moi = json.loads(chuoi)
    cfg = cau_hinh_mac_dinh(ch)
    cfg["dieu_kien"].update({k: v for k, v in moi.get("dieu_kien", {}).items() if k in cfg["dieu_kien"]})
    for k, v in moi.get("chi_so", {}).items():
        if k in cfg["chi_so"]:
            cfg["chi_so"][k].update({kk: vv for kk, vv in v.items() if kk in ("bat", "gia_tri", "trong_so")})
    if "so_ma" in moi:
        cfg["so_ma"] = int(moi["so_ma"])
    return cfg


def canh_bao_gia_tri(ch: dict, cfg: dict) -> list[str]:
    """Cảnh báo giá trị phi lý (KHÔNG sửa giá trị)."""
    cb = []
    for c in so_dang_ky(ch):
        v = cfg["chi_so"][c["id"]]
        if not v["bat"]:
            continue
        g = v["gia_tri"]
        if c["huong"] == "khoang":
            if g[0] > g[1]:
                cb.append(f"{c['ten']}: cận dưới {g[0]} lớn hơn cận trên {g[1]} nên không mã nào đạt.")
        elif c["don_vi"].startswith("%") and abs(g) > 300:
            cb.append(f"{c['ten']} = {g}%: giá trị rất bất thường, hãy kiểm tra lại.")
        elif c["id"] == "fscore" and not 0 <= g <= 9:
            cb.append(f"F-Score = {g}: thang điểm 0–9, ngưỡng ngoài thang khiến tất cả đạt hoặc không mã nào đạt.")
        elif c["id"] == "sigma_roa" and not 0 <= g <= 100:
            cb.append(f"Phân vị σROA = {g}: phân vị nằm trong 0–100.")
        if v["trong_so"] < 0:
            cb.append(f"{c['ten']}: trọng số âm ({v['trong_so']}) sẽ đảo chiều xếp hạng.")
    if cfg["dieu_kien"]["gtgd_toi_thieu"] < 0:
        cb.append("Ngưỡng thanh khoản âm: tương đương không lọc thanh khoản.")
    return cb


# ------------------------------------------------------------------ nhóm đủ điều kiện
def tang_du_dieu_kien(bang: pd.DataFrame, dk: dict, ma_bi_chan: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Áp điều kiện phân tích lên bảng đặc trưng MỘT tháng. Trả (bảng có cột du_dieu_kien, ly_do_loai, bảng số mã từng tầng).
    Tầng: danh sách ban đầu → đúng sàn chọn → có giao dịch → qua kiểm tra chất lượng → đủ thanh khoản → đủ số tháng
    → (thông tin) đủ dữ liệu BCTC cho F-Score/Buffett."""
    b = bang.copy()
    b["dung_san"] = b["san"].isin(dk["san"])
    b["co_gd"] = b["gia_cuoi"].notna()
    b["qua_chat_luong"] = ~b["ma"].isin(ma_bi_chan)
    b["du_thanh_khoan"] = b["gtgd_60"].fillna(0) >= dk["gtgd_toi_thieu"]
    b["du_so_thang"] = b["so_thang_ls"].fillna(0) >= dk["so_thang_toi_thieu"]
    buoc = ["dung_san", "co_gd", "qua_chat_luong", "du_thanh_khoan", "du_so_thang"]
    ly_do = {"dung_san": "Không thuộc sàn được chọn", "co_gd": "Không có giao dịch (đã huỷ niêm yết hoặc tạm ngừng)",
             "qua_chat_luong": "Bị chặn bởi kiểm tra chất lượng", "du_thanh_khoan": "GTGD bình quân 60 phiên dưới ngưỡng",
             "du_so_thang": "Chưa đủ số tháng lợi suất"}
    con = pd.Series(True, index=b.index)
    b["ly_do_loai"] = ""
    rows = [("Mã có lịch sử giá trong bảng phân tích (lấy từ danh sách cổ phiếu ban đầu HOSE, HNX, UPCoM)", len(b))]
    ten_tang = {"dung_san": f"Thuộc sàn được chọn ({', '.join(dk['san'])})", "co_gd": "Có giao dịch tháng gần nhất",
                "qua_chat_luong": "Qua kiểm tra chất lượng dữ liệu",
                "du_thanh_khoan": f"Đủ thanh khoản (GTGD bình quân ≥ {dk['gtgd_toi_thieu'] / 1e9:g} tỷ đồng)",
                "du_so_thang": f"Đủ {dk['so_thang_toi_thieu']} tháng lợi suất = NHÓM CỔ PHIẾU ĐỦ ĐIỀU KIỆN PHÂN TÍCH"}
    for c in buoc:
        b.loc[con & ~b[c], "ly_do_loai"] = ly_do[c]
        con &= b[c]
        rows.append((ten_tang[c], int(con.sum())))
    b["du_dieu_kien"] = con
    rows.append(("  trong đó phi tài chính có F-Score", int((con & b["fscore_9"].notna()).sum())))
    rows.append(("  trong đó phi tài chính đủ 5 năm BCTC (chấm được Buffett)", int((con & b["roe_tb5"].notna()).sum())))
    rows.append(("  trong đó doanh nghiệp tài chính (không chấm F-Score/Buffett)", int((con & b["la_tai_chinh"]).sum())))
    return b, pd.DataFrame(rows, columns=["tang", "so_ma"])


# ------------------------------------------------------------------ lọc và xếp hạng
def dat_chi_so(cot: pd.Series, c: dict, gia_tri) -> pd.Series:
    """Mã đạt một chỉ số (giá trị thiếu = KHÔNG đạt). gia_tri theo đơn vị nhập; quy đổi bằng he_so."""
    if c["huong"] == "khoang":
        lo, hi = gia_tri[0] * c["he_so"], gia_tri[1] * c["he_so"]
        return (cot >= lo) & (cot <= hi)
    nguong = gia_tri * c["he_so"]
    return (cot >= nguong - 1e-9 * max(1.0, abs(nguong))) if c["huong"] == ">=" else (cot <= nguong + 1e-9 * max(1.0, abs(nguong)))


def ap_bo_loc(b: pd.DataFrame, ch: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Áp lần lượt các chỉ số đang bật lên nhóm đủ điều kiện. Trả (bảng có cột dat_<id> và dat_tat_ca, phễu lọc)."""
    b = b.copy()
    con = b["du_dieu_kien"].copy()
    pheu = [("Nhóm cổ phiếu đủ điều kiện phân tích", int(con.sum()))]
    for c in so_dang_ky(ch):
        v = cfg["chi_so"][c["id"]]
        if not v["bat"]:
            continue
        b[f"dat_{c['id']}"] = dat_chi_so(b[c["cot"]], c, v["gia_tri"])
        con &= b[f"dat_{c['id']}"]
        nguong = f"[{v['gia_tri'][0]}; {v['gia_tri'][1]}]" if c["huong"] == "khoang" else f"{c['huong']} {v['gia_tri']}"
        pheu.append((f"+ {c['ten']} {nguong} {c['don_vi']}".strip(), int(con.sum())))
    b["dat_tat_ca"] = con
    return b, pd.DataFrame(pheu, columns=["buoc", "so_ma_con_lai"])


def diem_xep_hang(b: pd.DataFrame, ch: dict, cfg: dict) -> pd.Series:
    """Điểm 0–100 = trung bình có trọng số của hạng phân vị (so với TOÀN BỘ cổ phiếu đủ điều kiện) các chỉ số đang bật.
    Chỉ số mã không có giá trị thì bỏ khỏi trung bình của mã đó."""
    du = b["du_dieu_kien"]
    tu, mau = pd.Series(0.0, index=b.index), pd.Series(0.0, index=b.index)
    for c in so_dang_ky(ch):
        v = cfg["chi_so"][c["id"]]
        if not v["bat"] or v["trong_so"] == 0:
            continue
        x = b[c["cot"]].where(du).astype(float)
        if c["huong"] == "khoang":
            tam = (v["gia_tri"][0] + v["gia_tri"][1]) / 2 * c["he_so"]
            x = -(x - tam).abs()                  # càng gần tâm khoảng càng tốt
        elif c["xep_hang"] == "thap":
            x = -x
        pv = x.rank(pct=True) * 100
        co = pv.notna()
        tu[co] += v["trong_so"] * pv[co]
        mau[co] += v["trong_so"]
    return (tu / mau.where(mau > 0)).where(du)


def chay_bo_loc(bang_thang: pd.DataFrame, ch: dict, cfg: dict, ma_bi_chan: set) -> dict:
    """Trọn quy trình lọc cho MỘT tháng: điều kiện → bộ lọc → xếp hạng → N mã. Dùng chung cho web, pipeline, kiểm thử."""
    b, tang = tang_du_dieu_kien(bang_thang, cfg["dieu_kien"], ma_bi_chan)
    b, pheu = ap_bo_loc(b, ch, cfg)
    b["diem_xep_hang"] = diem_xep_hang(b, ch, cfg)
    top = b[b["dat_tat_ca"]].sort_values(["diem_xep_hang", "ma"], ascending=[False, True]).head(int(cfg["so_ma"]))
    return {"bang": b, "tang": tang, "pheu": pheu, "top": top}


def bo_dem_cau_hinh(da_thu: set, cfg: dict) -> int:
    """Thêm mã băm cấu hình vào tập đã thử trong phiên; trả số cấu hình khác nhau đã thử (cảnh báo đào bới dữ liệu)."""
    da_thu.add(ma_bam_cau_hinh(cfg))
    return len(da_thu)


def phan_vi_trong_nhom(b: pd.DataFrame, cot: str, ma: str) -> float:
    """Phân vị (0–100) của một mã theo một cột, so với toàn bộ cổ phiếu đủ điều kiện (dùng cho chatbot "nằm top x%")."""
    x = b.loc[b["du_dieu_kien"], ["ma", cot]].dropna()
    if ma not in set(x["ma"]):
        return np.nan
    return float(x[cot].rank(pct=True)[x["ma"] == ma].iloc[0] * 100)
