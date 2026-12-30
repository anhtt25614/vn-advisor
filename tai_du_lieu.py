"""TẢI DỮ LIỆU VN-ADVISOR (chạy độc lập, KHÔNG nằm trong app).

Cách chạy (lặp lại lệnh cho tới khi in "HOÀN THÀNH 100%"; mỗi lần chạy tiếp từ cache):
    .venv\\Scripts\\python.exe tai_du_lieu.py --toi_da_phut 7
    .venv\\Scripts\\python.exe tai_du_lieu.py --chi_hop_nhat      (chỉ gộp cache -> data/)

Nguồn (API công khai, cùng các nhà cung cấp mà thư viện vnstock dùng; chỉ cho học tập/cá nhân):
  - Danh sách mã, sàn, trạng thái niêm yết, cổ tức, BCTC năm: VNDirect api-finfo
  - Ngành ICB: Vietcap (trading/iq.vietcap.com.vn)
  - Giá ngày cổ phiếu: VNDirect dchart (chính, giá ĐÃ ĐIỀU CHỈNH); KBS, DNSE (dự phòng)
  - Chỉ số VN-Index, HNX-Index: KBS (chính); VNDirect, DNSE (dự phòng)
Không dùng vnstock: không cài được vào .venv.

Cache thô ở data_tho/ (không đưa lên web). Kết quả gộp ở data/ (mỗi file <= 20MB).
"""
import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

# Chạy được cả ở thư mục gốc lẫn trong quy_trinh/ (bản nộp): thêm thư mục chứa loi/ vào đường dẫn import
for _thu_muc in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
    if (_thu_muc / "loi").is_dir():
        sys.path.insert(0, str(_thu_muc))
        break

from loi.du_lieu import DATA, DATA_THO, doc_cau_hinh, ma_bam_file

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                         "Chrome/124.0 Safari/537.36", "Accept": "*/*"}
HEADERS_VCI = {**HEADERS, "Referer": "https://trading.vietcap.com.vn/", "Origin": "https://trading.vietcap.com.vn"}
URL_FINFO = "https://api-finfo.vndirect.com.vn/v4/"
URL_DCHART = "https://dchart-api.vndirect.com.vn/dchart/history"
URL_KBS = "https://kbbuddywts.kbsec.com.vn/iis-server/investment/"
URL_DNSE = "https://services.entrade.com.vn/chart-api/v2/ohlcs/"
URL_VCI_ALL = "https://trading.vietcap.com.vn/api/price/symbols/getAll"
URL_VCI_NGANH = "https://iq.vietcap.com.vn/api/iq-insight-service/v2/company/search-bar?language=1"
MAU_LOAI_HINH = {"FPT": "phi_tai_chinh", "VCB": "ngan_hang", "SSI": "chung_khoan", "BVH": "bao_hiem"}


# ---------------------------------------------------------------- gọi mạng
class KhongCoDuLieu(Exception):
    """Nguồn trả lỗi 4xx: coi như nguồn không có dữ liệu cho mã này."""


def goi_json(url: str, params: dict | None, ch: dict, headers: dict = HEADERS):
    """GET trả JSON; thử lại có lùi dần (2, 4, 8 giây...) khi lỗi mạng/HTTP."""
    so_lan = ch["du_lieu"]["so_lan_thu_lai"]
    for lan in range(so_lan + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=ch["du_lieu"]["thoi_gian_cho_giay"])
            if r.status_code == 429:
                raise requests.HTTPError("429 quá giới hạn tốc độ")
            if 400 <= r.status_code < 500:  # yêu cầu không hợp lệ/không có mã: không thử lại
                raise KhongCoDuLieu(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except KhongCoDuLieu:
            raise
        except Exception:
            if lan == so_lan:
                raise
            time.sleep(2 ** (lan + 1))
        finally:
            time.sleep(ch["du_lieu"]["nghi_giua_lan_goi_giay"])


def _unix(ngay: str) -> int:
    """YYYY-MM-DD -> giây unix (UTC)."""
    return int(datetime.strptime(ngay, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


# ---------------------------------------------------------------- danh sách mã
def tai_danh_sach_tho(ch: dict) -> None:
    """Tải 3 bảng danh sách (VNDirect, Vietcap getAll, Vietcap ngành) vào data_tho/."""
    vnd = goi_json(URL_FINFO + "stocks", {"q": "type:STOCK~floor:HOSE,HNX,UPCOM", "size": 9999}, ch)["data"]
    vci = goi_json(URL_VCI_ALL, None, ch, HEADERS_VCI)
    nganh = goi_json(URL_VCI_NGANH, None, ch, HEADERS_VCI)["data"]
    with open(DATA_THO / "danh_sach_tho.json", "w", encoding="utf-8") as f:
        json.dump({"vndirect": vnd, "vietcap_all": vci, "vietcap_nganh": nganh,
                   "thoi_diem": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}, f, ensure_ascii=False)


def lap_danh_sach(ch: dict) -> pd.DataFrame:
    """Gộp danh sách: mã, sàn, trạng thái, tên, ngày niêm yết/huỷ, ngành ICB, cờ tài chính."""
    with open(DATA_THO / "danh_sach_tho.json", encoding="utf-8") as f:
        tho = json.load(f)
    ds = pd.DataFrame(tho["vndirect"])
    ds = ds.rename(columns={"code": "ma", "floor": "san", "status": "trang_thai", "companyName": "ten",
                            "listedDate": "ngay_niem_yet", "delistedDate": "ngay_huy", "indexCode": "ro_chi_so"})
    for c in ["ngay_huy", "ro_chi_so"]:
        if c not in ds:
            ds[c] = None
    nganh = pd.DataFrame([{
        "ma": x["code"],
        "nganh_cap1": (x.get("icbLv1") or {}).get("name"),
        "nganh_cap2": (x.get("icbLv2") or {}).get("name"),
        "ma_icb2": (x.get("icbLv2") or {}).get("code"),
        "loai_dn": x.get("comTypeCode"),
    } for x in tho["vietcap_nganh"]]).drop_duplicates("ma")
    icb_all = pd.DataFrame(tho["vietcap_all"])[["symbol", "icbCode2"]].rename(columns={"symbol": "ma"}).drop_duplicates("ma")
    ds = ds.merge(nganh, on="ma", how="left").merge(icb_all, on="ma", how="left")
    ds["ma_icb2"] = ds["ma_icb2"].fillna(ds["icbCode2"])
    ds["ten"] = ds["ten"].astype(str).str.strip()
    ds["la_tai_chinh"] = ds["ma_icb2"].astype(str).isin(ch["du_lieu"]["nhom_tai_chinh_icb2"]) | ds["loai_dn"].isin(["NH", "CK", "BH"])
    cot = ["ma", "san", "trang_thai", "ten", "ngay_niem_yet", "ngay_huy", "ro_chi_so",
           "nganh_cap1", "nganh_cap2", "ma_icb2", "loai_dn", "la_tai_chinh"]
    return ds[cot].sort_values(["san", "ma"]).reset_index(drop=True)


def hang_doi(ds: pd.DataFrame, ch: dict, chi_san: list[str] | None = None) -> list[tuple[str, str]]:
    """Thứ tự tải: chỉ số -> HOSE -> HNX -> UPCoM (TOÀN BỘ mã, gồm mã đã huỷ niêm yết); trong mỗi sàn: mã thuộc rổ
    chỉ số (thanh khoản cao) trước, mã đang niêm yết trước mã đã huỷ. chi_san: chỉ lấy các sàn này (tham số --san).
    Trả danh sách (loại việc, mã)."""
    viec = [("chi_so", m) for m in ch["du_lieu"]["chi_so"]]
    for san in ch["du_lieu"]["san_tai"]:
        if chi_san and san not in chi_san:
            continue
        con = ds[ds["san"] == san].copy()
        con["_uu_tien"] = con["ro_chi_so"].isna().astype(int) + 2 * (con["trang_thai"] != "listed").astype(int)
        for ma in con.sort_values(["_uu_tien", "ma"])["ma"]:
            viec.append(("gia", ma))
            viec.append(("bctc", ma))
    return viec


# ---------------------------------------------------------------- giá
def gia_vndirect(ma: str, bd: str, kt: str, ch: dict) -> pd.DataFrame:
    """Giá ngày VNDirect dchart (cổ phiếu: nghìn đồng, đã điều chỉnh) -> đổi sang đồng."""
    d = goi_json(URL_DCHART, {"resolution": "D", "symbol": ma, "from": _unix(bd), "to": _unix(kt) + 86400}, ch)
    if not d.get("t"):
        return pd.DataFrame()
    df = pd.DataFrame({"ngay": pd.to_datetime(d["t"], unit="s").normalize(), "open": d["o"], "high": d["h"],
                       "low": d["l"], "close": d["c"], "volume": d["v"]})
    if ma not in ch["du_lieu"]["chi_so"]:
        df[["open", "high", "low", "close"]] *= 1000
    return df


def gia_kbs(ma: str, bd: str, kt: str, ch: dict) -> pd.DataFrame:
    """Giá ngày KBS (cổ phiếu: đồng; chỉ số: điểm)."""
    loai = "index" if ma in ch["du_lieu"]["chi_so"] else "stocks"
    f = lambda s: datetime.strptime(s, "%Y-%m-%d").strftime("%d-%m-%Y")
    rows = goi_json(f"{URL_KBS}{loai}/{ma}/data_day", {"sdate": f(bd), "edate": f(kt)}, ch).get("data_day") or []
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).rename(columns={"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"})
    df["ngay"] = pd.to_datetime(df["t"]).dt.normalize()
    return df[["ngay", "open", "high", "low", "close", "volume"]]


def gia_dnse(ma: str, bd: str, kt: str, ch: dict) -> pd.DataFrame:
    """Giá ngày DNSE (cổ phiếu: nghìn đồng -> đồng)."""
    la_cs = ma in ch["du_lieu"]["chi_so"]
    d = goi_json(URL_DNSE + ("index" if la_cs else "stock"),
                 {"from": _unix(bd), "to": _unix(kt) + 86400, "symbol": ma, "resolution": "1D"}, ch)
    if not d.get("t"):
        return pd.DataFrame()
    df = pd.DataFrame({"ngay": (pd.to_datetime(d["t"], unit="s") + pd.Timedelta(hours=7)).normalize(),
                       "open": d["o"], "high": d["h"], "low": d["l"], "close": d["c"], "volume": d["v"]})
    if not la_cs:
        df[["open", "high", "low", "close"]] *= 1000
    return df


def tai_gia(ma: str, bd: str, kt: str, ch: dict) -> tuple[pd.DataFrame, list]:
    """Thử lần lượt các nguồn; chỉ số dùng KBS trước (VNDirect thiếu VN-Index trước 8/2017, không có HNX-Index)."""
    nguon = [("VNDirect", gia_vndirect), ("KBS", gia_kbs), ("DNSE", gia_dnse)]
    if ma in ch["du_lieu"]["chi_so"]:
        nguon = [nguon[1], nguon[0], nguon[2]]
    loi = []
    for ten, ham in nguon:
        try:
            df = ham(ma, bd, kt, ch)
            if len(df):
                for c in ["open", "high", "low", "close", "volume"]:  # một số nguồn trả số dạng chuỗi
                    df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
                df["nguon"] = ten
                return df.drop_duplicates("ngay").sort_values("ngay"), loi
            loi.append(f"{ten}: rỗng")
        except KhongCoDuLieu as e:
            loi.append(f"{ten}: rỗng ({e})")
        except Exception as e:
            loi.append(f"{ten}: {str(e)[:120]}")
    return pd.DataFrame(), loi


# ---------------------------------------------------------------- BCTC, chỉ tiêu, cổ tức
def tai_bctc(ma: str, ch: dict) -> pd.DataFrame:
    """BCTC NĂM (mọi mô hình báo cáo) từ VNDirect api-finfo, dạng dài."""
    tu = f"{ch['du_lieu']['nam_bctc_tu']}-01-01"
    d = goi_json(URL_FINFO + "financial_statements",
                 {"q": f"code:{ma}~reportType:ANNUAL~fiscalDate:gte:{tu}", "size": 20000}, ch).get("data") or []
    if not d:
        return pd.DataFrame()
    df = pd.DataFrame(d)
    return pd.DataFrame({"ma": ma, "nam": pd.to_datetime(df["fiscalDate"]).dt.year.astype("int16"),
                         "mo_hinh": df["modelType"].astype("int16"), "ma_chi_tieu": df["itemCode"].astype("int64"),
                         "gia_tri": df["numericValue"].astype("float64"),
                         "ngay_tao_nguon": df.get("createdDate")})


def tai_chi_tieu(ch: dict) -> pd.DataFrame:
    """Bảng tên chỉ tiêu theo từng loại hình doanh nghiệp (lấy theo mã mẫu)."""
    bang = []
    for ma, loai in MAU_LOAI_HINH.items():
        d = goi_json(URL_FINFO + "financial_models",
                     {"sort": "displayOrder:asc", "q": f"codeList:{ma}~displayLevel:0,1,2,3", "size": 5000}, ch)["data"]
        for x in d:
            bang.append({"loai_hinh": loai, "mo_hinh": int(x["modelType"]), "ten_mo_hinh": x.get("modelTypeName"),
                         "ma_chi_tieu": int(x["itemCode"]), "ten_vi": (x.get("itemVnName") or "").strip(),
                         "ten_en": (x.get("itemEnName") or "").strip(), "cap": x.get("displayLevel"),
                         "thu_tu": x.get("displayOrder"), "chuan_muc": x.get("note")})
    return pd.DataFrame(bang)


def tai_co_tuc(ch: dict) -> pd.DataFrame:
    """Sự kiện cổ tức tiền, cổ tức cổ phiếu, cổ phiếu thưởng (toàn thị trường, phân trang)."""
    bang, trang = [], 1
    while True:
        d = goi_json(URL_FINFO + "events", {"q": "type:DIVIDEND,STOCKDIV,KINDDIV~locale:VN~effectiveDate:gte:2015-01-01",
                                            "size": 5000, "page": trang}, ch)
        bang += d.get("data") or []
        if trang >= d.get("totalPages", 1):
            break
        trang += 1
    df = pd.DataFrame(bang)
    cot = {"code": "ma", "type": "loai", "typeDesc": "mo_ta", "note": "ghi_chu", "dividend": "tien_moi_cp",
           "ratio": "ty_le", "disclosureDate": "ngay_cong_bo", "effectiveDate": "ngay_gdkhq", "actualDate": "ngay_thuc_hien"}
    for c in cot:
        if c not in df:
            df[c] = None
    return df[list(cot)].rename(columns=cot).drop_duplicates()


# ---------------------------------------------------------------- vòng tải
def duong_cache(loai: str, ma: str) -> Path:
    """Đường dẫn file cache của một việc."""
    thu_muc = {"chi_so": "gia", "gia": "gia", "bctc": "bctc"}[loai]
    return DATA_THO / thu_muc / f"{ma}.parquet"


def doc_nhat_ky_rong() -> set:
    """Các việc đã xác nhận nguồn KHÔNG có dữ liệu (không thử lại mãi)."""
    p = DATA_THO / "khong_co_du_lieu.csv"
    if not p.exists():
        return set()
    d = pd.read_csv(p, encoding="utf-8")
    return set(zip(d["loai"], d["ma"]))


def ghi_dong(ten_file: str, dong: dict) -> None:
    """Nối một dòng vào file nhật ký csv trong data_tho/."""
    p = DATA_THO / ten_file
    pd.DataFrame([dong]).to_csv(p, mode="a", header=not p.exists(), index=False, encoding="utf-8")


def lam_mot_viec(loai: str, ma: str, bd: str, kt: str, ch: dict) -> str:
    """Tải một việc và lưu cache. Trả 'ok', 'rong' hoặc 'loi'."""
    try:
        if loai == "bctc":
            df, loi = tai_bctc(ma, ch), []
        else:
            df, loi = tai_gia(ma, bd, kt, ch)
    except Exception as e:
        df, loi = pd.DataFrame(), [str(e)[:150]]
    if len(df):
        duong_cache(loai, ma).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(duong_cache(loai, ma), index=False)
        return "ok"
    la_rong = all(("rỗng" in x) for x in loi) or (loai == "bctc" and not loi)
    ghi_dong("khong_co_du_lieu.csv" if la_rong else "loi_tai.csv",
             {"loai": loai, "ma": ma, "thoi_diem": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "chi_tiet": " | ".join(loi)})
    return "rong" if la_rong else "loi"


def cap_nhat_mot_viec(loai: str, ma: str, kt: str, ch: dict) -> str:
    """Chế độ --cap_nhat: giá thì tải tiếp từ ngày cuối trong cache (lùi 7 ngày để chồng lấn) rồi nối; BCTC thì tải lại
    nếu cache chưa có báo cáo năm gần nhất. Trả 'ok', 'khong_doi' hoặc 'loi'."""
    p = duong_cache(loai, ma)
    cu = pd.read_parquet(p)
    try:
        if loai == "bctc":
            if int(cu["nam"].max()) >= datetime.now().year - 1:
                return "khong_doi"
            moi = tai_bctc(ma, ch)
            if len(moi):
                moi.to_parquet(p, index=False)
                return "ok"
            return "khong_doi"
        tu = (cu["ngay"].max() - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        moi, _ = tai_gia(ma, tu, kt, ch)
        if len(moi):
            gop = pd.concat([cu[cu["ngay"] < moi["ngay"].min()], moi], ignore_index=True)
            gop.drop_duplicates("ngay", keep="last").sort_values("ngay").to_parquet(p, index=False)
            return "ok"
        return "khong_doi"
    except Exception:
        return "loi"


def chay_cap_nhat(ch: dict, toi_da_phut: float, chi_san: list[str] | None) -> float:
    """Chạy chế độ cập nhật cho mọi việc đã có cache; ghi việc đã làm trong ngày để chạy lại thì tiếp tục."""
    kt = datetime.now().strftime("%Y-%m-%d")
    nhat_ky = DATA_THO / f"cap_nhat_{kt}.txt"
    da_lam = set(nhat_ky.read_text(encoding="utf-8").split()) if nhat_ky.exists() else set()
    viec = [(l, m) for l, m in hang_doi(lap_danh_sach(ch), ch, chi_san) if duong_cache(l, m).exists()]
    con_lai = [(l, m) for l, m in viec if f"{l}:{m}" not in da_lam]
    print(f"Cập nhật: {len(viec)} việc có cache, còn {len(con_lai)}.")
    t0, dem = time.time(), {"ok": 0, "khong_doi": 0, "loi": 0}
    with open(nhat_ky, "a", encoding="utf-8") as f:
        for loai, ma in con_lai:
            if time.time() - t0 > toi_da_phut * 60:
                print("Hết thời gian cho phép của lần chạy này; chạy lại lệnh để tiếp tục.")
                break
            kq = cap_nhat_mot_viec(loai, ma, kt, ch)
            dem[kq] += 1
            if kq != "loi":
                f.write(f"{loai}:{ma}\n")
                da_lam.add(f"{loai}:{ma}")
    ty_le = 100 * sum(f"{l}:{m}" in da_lam for l, m in viec) / max(len(viec), 1)
    print(f"Lần này: {dem}. Tiến độ cập nhật: {ty_le:.1f}%")
    return ty_le


def chay_tai(ch: dict, toi_da_phut: float, chi_san: list[str] | None = None) -> float:
    """Chạy hàng đợi tới khi xong hoặc hết thời gian; trả % hoàn thành."""
    DATA_THO.mkdir(exist_ok=True)
    if not (DATA_THO / "danh_sach_tho.json").exists():
        tai_danh_sach_tho(ch)
    if not (DATA_THO / "chi_tieu.parquet").exists():
        tai_chi_tieu(ch).to_parquet(DATA_THO / "chi_tieu.parquet", index=False)
    if not (DATA_THO / "co_tuc.parquet").exists():
        tai_co_tuc(ch).to_parquet(DATA_THO / "co_tuc.parquet", index=False)
    ds = lap_danh_sach(ch)
    bd = ch["du_lieu"]["bat_dau"]
    kt = ch["du_lieu"]["ket_thuc"] or datetime.now().strftime("%Y-%m-%d")
    viec = hang_doi(ds, ch, chi_san)
    da_rong = doc_nhat_ky_rong()
    con_lai = [(l, m) for l, m in viec if not duong_cache(l, m).exists() and (l, m) not in da_rong]
    print(f"Tổng {len(viec)} việc, còn {len(con_lai)}.")
    t0 = time.time()
    dem = {"ok": 0, "rong": 0, "loi": 0}
    for i, (loai, ma) in enumerate(con_lai, 1):
        if time.time() - t0 > toi_da_phut * 60:
            print("Hết thời gian cho phép của lần chạy này; chạy lại lệnh để tiếp tục.")
            break
        dem[lam_mot_viec(loai, ma, bd, kt, ch)] += 1
        if i % 50 == 0:
            print(f"  ... {i}/{len(con_lai)} {dem} ({(time.time() - t0) / 60:.1f} phút)", flush=True)
    xong, tong, ty_le = tinh_ty_le(viec)
    print(f"Lần này: {dem}. Tiến độ chung: {xong}/{tong} = {ty_le:.1f}%")
    return ty_le


def tinh_ty_le(viec: list | None = None, ch: dict | None = None) -> tuple[int, int, float]:
    """Đếm việc đã xong (có cache hoặc đã xác nhận không có dữ liệu) trên tổng hàng đợi."""
    if viec is None:
        viec = hang_doi(lap_danh_sach(ch), ch)
    da_rong = doc_nhat_ky_rong()
    xong = sum(1 for l, m in viec if duong_cache(l, m).exists() or (l, m) in da_rong)
    return xong, len(viec), 100 * xong / len(viec)


# ---------------------------------------------------------------- hợp nhất
def doc_cache(thu_muc: str, cac_ma: list[str]) -> pd.DataFrame:
    """Đọc và nối các file cache của danh sách mã."""
    bang = []
    for ma in cac_ma:
        p = DATA_THO / thu_muc / f"{ma}.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            d.insert(0, "ma", ma) if "ma" not in d else None
            bang.append(d)
    return pd.concat(bang, ignore_index=True) if bang else pd.DataFrame()


def ghi_parquet(df: pd.DataFrame, ten: str, gioi_han_mb: float) -> dict:
    """Ghi parquet (nén zstd) vào data/; trả thông tin file. Vượt giới hạn thì báo lỗi (người gọi tự chia nhỏ)."""
    p = DATA / ten
    df.to_parquet(p, index=False, compression="zstd")
    mb = p.stat().st_size / 1e6
    if mb > gioi_han_mb:
        p.unlink()
        raise OverflowError(f"{ten} = {mb:.1f}MB vượt {gioi_han_mb}MB")
    return {"so_dong": int(len(df)), "so_ma": int(df["ma"].nunique()) if "ma" in df else None, "dung_luong_mb": round(mb, 2)}


def ghi_theo_khoang_nam(df: pd.DataFrame, tien_to: str, cot_nam: pd.Series, nam_dau: int, nam_cuoi: int, gioi_han_mb: float) -> dict:
    """Ghi df (các năm nam_dau..nam_cuoi) thành một file <tien_to>_<đầu>_<cuối>.parquet; quá giới hạn thì chia đôi khoảng năm."""
    phan = df[(cot_nam >= nam_dau) & (cot_nam <= nam_cuoi)]
    if phan.empty:
        return {}
    ten = f"{tien_to}_{nam_dau}_{nam_cuoi}.parquet"
    try:
        return {ten: ghi_parquet(phan, ten, gioi_han_mb)}
    except OverflowError:
        if nam_dau == nam_cuoi:
            raise
        giua = (nam_dau + nam_cuoi) // 2
        c = cot_nam.loc[phan.index]
        return {**ghi_theo_khoang_nam(phan, tien_to, c, nam_dau, giua, gioi_han_mb),
                **ghi_theo_khoang_nam(phan, tien_to, c, giua + 1, nam_cuoi, gioi_han_mb)}


def hop_nhat(ch: dict, ty_le: float | None) -> dict:
    """Gộp cache -> data/ (giá theo SÀN và GIAI ĐOẠN, BCTC theo sàn; mỗi file ≤ giới hạn) và ghi metadata.json có SHA256."""
    DATA.mkdir(exist_ok=True)
    gh = ch["du_lieu"]["dung_luong_file_toi_da_mb"]
    for p in list(DATA.glob("gia_ngay_*.parquet")) + list(DATA.glob("bctc_nam*.parquet")):
        p.unlink()  # xoá bản gộp cũ để không lẫn cách đặt tên cũ
    ds = lap_danh_sach(ch)
    files = {}
    ds.to_csv(DATA / "danh_sach_ma.csv", index=False, encoding="utf-8")
    files["danh_sach_ma.csv"] = {"so_dong": len(ds), "nguon": "VNDirect api-finfo (sàn, trạng thái) + Vietcap (ngành ICB)"}

    chi_so = doc_cache("gia", list(ch["du_lieu"]["chi_so"]))
    chi_so.to_csv(DATA / "chi_so.csv", index=False, encoding="utf-8")
    files["chi_so.csv"] = {"so_dong": len(chi_so), "so_ma": int(chi_so["ma"].nunique()),
                           "nguon_theo_ma": chi_so.groupby("ma")["nguon"].agg(lambda s: sorted(set(s))).to_dict(),
                           "ngay_dau": str(chi_so["ngay"].min().date()), "ngay_cuoi": str(chi_so["ngay"].max().date()),
                           "don_vi": "điểm; chỉ số GIÁ (không gồm cổ tức)"}
    co_gia, co_bctc, nguon_gia, ngay_cuoi = set(), set(), {}, []
    nam_hien_tai = datetime.now().year
    for san in ch["du_lieu"]["san_tai"]:
        cac_ma = ds.loc[ds["san"] == san, "ma"].tolist()
        gia = doc_cache("gia", cac_ma)
        if len(gia):
            gia["volume"] = gia["volume"].astype("float64")
            nam = gia["ngay"].dt.year
            moi = {**ghi_theo_khoang_nam(gia, f"gia_ngay_{san}", nam, 2016, 2020, gh),
                   **ghi_theo_khoang_nam(gia, f"gia_ngay_{san}", nam, 2021, nam_hien_tai, gh)}
            for k in moi:
                moi[k].update({"san": san, "don_vi": "đồng/cổ phiếu; giá ĐÃ ĐIỀU CHỈNH (cổ tức, chia tách, thưởng) theo nguồn"})
            files.update(moi)
            co_gia |= set(gia["ma"])
            ngay_cuoi.append(gia["ngay"].max())
            for k, v in gia.groupby("nguon")["ma"].nunique().items():
                nguon_gia[k] = nguon_gia.get(k, 0) + int(v)
        bctc = doc_cache("bctc", cac_ma).drop(columns=["ngay_tao_nguon"], errors="ignore")
        if len(bctc):
            moi = ghi_theo_khoang_nam(bctc, f"bctc_nam_{san}", bctc["nam"], int(bctc["nam"].min()), int(bctc["nam"].max()), gh)
            for k in moi:
                moi[k].update({"san": san, "nguon": "VNDirect api-finfo financial_statements (ANNUAL)", "don_vi": "đồng",
                               "cot": "ma, nam, mo_hinh (1 cân đối, 2 KQKD, 3 LCTT; mô hình khác = DN tài chính), ma_chi_tieu, gia_tri"})
            files.update(moi)
            co_bctc |= set(bctc["ma"])
    ct = pd.read_parquet(DATA_THO / "chi_tieu.parquet")
    ct.to_csv(DATA / "chi_tieu_bctc.csv", index=False, encoding="utf-8")
    files["chi_tieu_bctc.csv"] = {"so_dong": len(ct), "nguon": "VNDirect api-finfo financial_models"}
    ct2 = pd.read_parquet(DATA_THO / "co_tuc.parquet")
    ct2.to_csv(DATA / "co_tuc.csv", index=False, encoding="utf-8")
    files["co_tuc.csv"] = {"so_dong": len(ct2), "so_ma": int(ct2["ma"].nunique()), "nguon": "VNDirect api-finfo events",
                           "ghi_chu": "DIVIDEND = cổ tức tiền (đồng/cp); STOCKDIV/KINDDIV = cổ tức cổ phiếu/cổ phiếu thưởng"}

    # Số mã theo sàn và mã không tải được
    theo_san = {}
    for san, g in ds.groupby("san"):
        theo_san[san] = {"tong": int(len(g)), "dang_niem_yet": int((g["trang_thai"] == "listed").sum()),
                         "da_huy": int((g["trang_thai"] != "listed").sum()),
                         "co_gia": int(g["ma"].isin(co_gia).sum()), "co_bctc": int(g["ma"].isin(co_bctc).sum())}
    for k in [k for k in files if k.startswith("gia_ngay")]:
        files[k]["so_ma_theo_nguon_toan_bo"] = nguon_gia
    khong_co = pd.read_csv(DATA_THO / "khong_co_du_lieu.csv", encoding="utf-8") if (DATA_THO / "khong_co_du_lieu.csv").exists() else pd.DataFrame()
    loi_tai = pd.read_csv(DATA_THO / "loi_tai.csv", encoding="utf-8") if (DATA_THO / "loi_tai.csv").exists() else pd.DataFrame()
    if len(loi_tai):  # chỉ giữ lỗi của việc vẫn chưa có cache
        loi_tai = loi_tai[[not duong_cache(l, m).exists() for l, m in zip(loi_tai["loai"], loi_tai["ma"])]].drop_duplicates(["loai", "ma"], keep="last")
        if len(khong_co):  # lỗi cũ mà lần thử sau đã xác nhận "không có dữ liệu" thì không còn là lỗi
            da_xac_nhan = set(zip(khong_co["loai"], khong_co["ma"]))
            loi_tai = loi_tai[[(l, m) not in da_xac_nhan for l, m in zip(loi_tai["loai"], loi_tai["ma"])]]
    with open(DATA_THO / "danh_sach_tho.json", encoding="utf-8") as f:
        tg_ds = json.load(f)["thoi_diem"]
    meta = {
        "thoi_diem_tai": datetime.fromtimestamp(max(p.stat().st_mtime for p in (DATA_THO / "gia").glob("*.parquet"))).strftime("%Y-%m-%d %H:%M:%S"),
        "thoi_diem_danh_sach": tg_ds,
        "thoi_diem_hop_nhat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nguon_tom_tat": "VNDirect (giá, BCTC, danh sách, cổ tức), KBS (chỉ số), Vietcap (ngành ICB)",
        "dieu_kien_su_dung": ch["du_an"]["dieu_kien_du_lieu"],
        "khoang_thoi_gian": [ch["du_lieu"]["bat_dau"], str(max(ngay_cuoi).date())],
        "phien_ban": {"python": sys.version.split()[0], "pandas": pd.__version__, "requests": requests.__version__,
                      "he_dieu_hanh": platform.system(), "vnstock": "không dùng (không cài được, xem nhật ký)"},
        "ty_le_hoan_thanh_phan_tram": None if ty_le is None else round(ty_le, 1),
        "so_ma_theo_san": theo_san,
        "files": files,
        "gia_dieu_chinh": "Có: giá cổ phiếu VNDirect đã điều chỉnh cổ tức tiền, chia tách, thưởng cổ phiếu. Chỉ số là chỉ số giá.",
        "lai_suat_tpcp_10_nam": "Nguồn không cung cấp: dùng Rf GIẢ ĐỊNH trong cau_hinh.yaml",
        "du_mua_ban": "Không có dữ liệu sổ lệnh/dư mua-dư bán.",
        "ma_khong_co_du_lieu": khong_co.drop_duplicates(["loai", "ma"]).to_dict("records") if len(khong_co) else [],
        "ma_loi_chua_tai_duoc": loi_tai.to_dict("records") if len(loi_tai) else [],
        "song_sot": "ĐÃ xử lý một phần: danh sách gồm mã đã huỷ niêm yết mà nguồn VNDirect còn lưu (giá tới ngày huỷ).",
    }
    for ten, tt in files.items():  # mã băm SHA256 từng file để notebook/Colab kiểm tính toàn vẹn
        tt["sha256"] = ma_bam_file(DATA / ten)
        tt.setdefault("dung_luong_mb", round((DATA / ten).stat().st_size / 1e6, 2))
    with open(DATA / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
    return meta


def main() -> None:
    """Điểm vào dòng lệnh."""
    ch = doc_cau_hinh()
    ap = argparse.ArgumentParser(description="Tải dữ liệu VN-Advisor (chạy lại được, tiếp tục từ cache)")
    ap.add_argument("--toi_da_phut", type=float, default=ch["du_lieu"]["toi_da_phut_mac_dinh"])
    ap.add_argument("--chi_hop_nhat", action="store_true")
    ap.add_argument("--thu_lai_loi", action="store_true", help="xoá nhật ký 'không có dữ liệu' để thử lại")
    ap.add_argument("--san", nargs="+", choices=["HOSE", "HNX", "UPCOM"], help="chỉ tải các sàn này")
    ap.add_argument("--cap_nhat", action="store_true", help="chỉ tải phần dữ liệu mới cho các mã đã có cache")
    ap.add_argument("--khong_hop_nhat", action="store_true", help="chỉ tải, chưa gộp vào data/")
    a = ap.parse_args()
    if a.thu_lai_loi and (DATA_THO / "khong_co_du_lieu.csv").exists():
        (DATA_THO / "khong_co_du_lieu.csv").unlink()
    if a.chi_hop_nhat:
        ty_le = tinh_ty_le(ch=ch)[2]
    elif a.cap_nhat:
        chay_cap_nhat(ch, a.toi_da_phut, a.san)
        ty_le = tinh_ty_le(ch=ch)[2]
    else:
        ty_le = chay_tai(ch, a.toi_da_phut, a.san)
    print(f"TIẾN ĐỘ {ty_le:.1f}%")
    if a.khong_hop_nhat:
        if ty_le >= 100:
            print("HOÀN THÀNH 100%")
        return
    meta = hop_nhat(ch, ty_le)
    print("Đã gộp vào data/:", {k: v.get("dung_luong_mb", v.get("so_dong")) for k, v in meta["files"].items()})
    if ty_le is not None and ty_le >= 100:
        print("HOÀN THÀNH 100%")


if __name__ == "__main__":
    main()
