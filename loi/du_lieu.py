"""Cấu hình, đường dẫn và đọc dữ liệu đã gộp trong data/ (giá theo sàn và giai đoạn, BCTC, danh sách mã).

Dùng chung cho tai_du_lieu.py, chay_pipeline.py, app.py và notebook Colab.
Đọc giá có thể lọc theo mã (pyarrow filters) để web không nạp toàn bộ hàng triệu dòng vào bộ nhớ.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

GOC = Path(__file__).resolve().parent.parent
DATA = GOC / "data"
KET_QUA = GOC / "ket_qua"
DATA_THO = GOC / "data_tho"


# ------------------------------------------------------------------ cấu hình
def doc_cau_hinh(duong_dan: Path | None = None) -> dict:
    """Đọc cau_hinh.yaml thành dict."""
    with open(duong_dan or (GOC / "cau_hinh.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f)


def ma_bam_file(p: Path) -> str:
    """Mã băm SHA256 của một file (đọc theo khối)."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def ma_bam_dict(d: dict) -> str:
    """Mã băm ngắn (12 ký tự) của một cấu hình dạng dict, sắp khoá để ổn định."""
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ đọc data/
def doc_danh_sach() -> pd.DataFrame:
    """Danh sách mã: sàn, trạng thái niêm yết, tên, ngành ICB, cờ tài chính."""
    ds = pd.read_csv(DATA / "danh_sach_ma.csv", encoding="utf-8", dtype={"ma_icb2": str})
    ds["la_tai_chinh"] = ds["la_tai_chinh"].astype(bool)
    return ds


def file_gia(san: list[str] | None = None) -> list[Path]:
    """Các file giá ngày theo sàn (gia_ngay_<SÀN>_<giai đoạn>.parquet)."""
    ds = sorted(DATA.glob("gia_ngay_*_*.parquet"))
    return [p for p in ds if san is None or p.stem.split("_")[2] in san]


def doc_gia(cac_ma: list[str] | None = None, san: list[str] | None = None, cot: list[str] | None = None) -> pd.DataFrame:
    """Giá ngày (đồng, đã điều chỉnh). cac_ma/san: chỉ đọc phần cần (tiết kiệm bộ nhớ); cot: chỉ các cột cần."""
    loc = [("ma", "in", list(cac_ma))] if cac_ma is not None else None
    bang = [pd.read_parquet(p, columns=cot, filters=loc) for p in file_gia(san)]
    bang = [b for b in bang if len(b)]
    if not bang:
        return pd.DataFrame(columns=cot or ["ma", "ngay", "open", "high", "low", "close", "volume"])
    g = pd.concat(bang, ignore_index=True)
    g["ngay"] = pd.to_datetime(g["ngay"])
    if "ma" in g:
        g["ma"] = g["ma"].astype(str)
    return g.sort_values(["ma", "ngay"]).reset_index(drop=True)


def doc_chi_so() -> pd.DataFrame:
    """Chỉ số VN-Index, HNX-Index (điểm, chỉ số GIÁ, không gồm cổ tức)."""
    d = pd.read_csv(DATA / "chi_so.csv", encoding="utf-8", parse_dates=["ngay"])
    return d.sort_values(["ma", "ngay"]).reset_index(drop=True)


def doc_bctc(cac_ma: list[str] | None = None) -> pd.DataFrame:
    """BCTC năm dạng dài: ma, nam, mo_hinh, ma_chi_tieu, gia_tri (một hoặc nhiều file bctc_nam*.parquet)."""
    loc = [("ma", "in", list(cac_ma))] if cac_ma is not None else None
    bang = [pd.read_parquet(p, filters=loc) for p in sorted(DATA.glob("bctc_nam*.parquet"))]
    b = pd.concat(bang, ignore_index=True)
    b["ma"] = b["ma"].astype(str)
    return b


def doc_co_tuc() -> pd.DataFrame:
    """Sự kiện cổ tức (tiền, cổ phiếu, thưởng)."""
    return pd.read_csv(DATA / "co_tuc.csv", encoding="utf-8")


def doc_metadata() -> dict:
    """metadata.json của bộ dữ liệu."""
    with open(DATA / "metadata.json", encoding="utf-8") as f:
        return json.load(f)


def kiem_ma_bam(meta: dict | None = None) -> list[str]:
    """So mã băm SHA256 từng file trong data/ với metadata.json. Trả danh sách file sai/thiếu (rỗng = khớp)."""
    meta = meta or doc_metadata()
    sai = []
    for ten, tt in meta.get("files", {}).items():
        p = DATA / ten
        if not p.exists():
            sai.append(f"{ten}: thiếu file")
        elif tt.get("sha256") and ma_bam_file(p) != tt["sha256"]:
            sai.append(f"{ten}: mã băm không khớp")
    return sai


# ------------------------------------------------------------------ lợi suất tháng
def thang_cuoi_du(ngay_cuoi: pd.Timestamp) -> pd.Period:
    """Tháng gần nhất còn đủ dữ liệu: nếu ngày cuối chưa tới 7 ngày cuối tháng thì bỏ tháng đó."""
    p = pd.Timestamp(ngay_cuoi).to_period("M")
    return p if (p.end_time.normalize() - pd.Timestamp(ngay_cuoi).normalize()).days <= 7 else p - 1


def gia_cuoi_thang(gia: pd.DataFrame, ngay_cuoi: pd.Timestamp | None = None) -> pd.DataFrame:
    """Giá đóng cửa cuối tháng (tháng × mã). Tháng mã không có phiên nào có khối lượng > 0 = NaN (KHÔNG điền 0)."""
    g = gia[["ma", "ngay", "close"] + (["volume"] if "volume" in gia else [])].copy()
    g["thang"] = g["ngay"].dt.to_period("M")
    co_gd = g[g["volume"].fillna(0) > 0] if "volume" in g else g
    gct = co_gd.sort_values("ngay").groupby(["thang", "ma"])["close"].last().unstack()
    ngay_cuoi = ngay_cuoi if ngay_cuoi is not None else gia["ngay"].max()
    gct = gct[gct.index <= thang_cuoi_du(ngay_cuoi)]
    return gct.reindex(pd.period_range(gct.index.min(), gct.index.max(), freq="M"))


def loi_suat_don(gct: pd.DataFrame) -> pd.DataFrame:
    """Lợi suất đơn tháng = P_t / P_{t-1} − 1; thiếu một trong hai tháng thì NaN."""
    return gct / gct.shift(1) - 1


def ma_ngung_giao_dich(gia: pd.DataFrame, gct: pd.DataFrame) -> pd.Series:
    """Tháng cuối cùng có giao dịch của các mã KHÔNG còn phiên nào sau đó cho tới ngày cuối của dữ liệu (index = mã)."""
    cuoi = gia[gia["volume"].fillna(0) > 0].groupby("ma")["ngay"].max().dt.to_period("M")
    return cuoi[(cuoi < gct.index.max()) & cuoi.index.isin(gct.columns)]


def loi_suat_nam_giu(gct: pd.DataFrame, ngung: pd.Series, ty_le_mat: float) -> pd.DataFrame:
    """Lợi suất tháng của người ĐANG NẮM GIỮ. Khác loi_suat_don ở hai chỗ: tháng không có giao dịch tính theo giá khớp gần nhất
    (lợi suất dồn vào tháng giao dịch lại); mã ngừng hẳn thì tháng kế tiếp ghi −ty_le_mat (GIẢ ĐỊNH), các tháng sau để trống."""
    g = gct.ffill()
    ls = g / g.shift(1) - 1
    for m, t in ngung.items():
        ls.loc[ls.index > t, m] = np.nan
        if t + 1 in ls.index:
            ls.loc[t + 1, m] = -ty_le_mat
    return ls


def loi_suat_log(gct: pd.DataFrame) -> pd.DataFrame:
    """Lợi suất log tháng = ln(P_t / P_{t-1})."""
    return np.log(gct / gct.shift(1))


def loi_suat_chi_so(chi_so: pd.DataFrame, ma: str = "VNINDEX", ngay_cuoi: pd.Timestamp | None = None) -> pd.Series:
    """Lợi suất đơn tháng của một chỉ số."""
    g = chi_so[chi_so["ma"] == ma][["ma", "ngay", "close"]].assign(volume=1.0)
    return loi_suat_don(gia_cuoi_thang(g, ngay_cuoi))[ma]


def doc_ket_qua(ten: str) -> pd.DataFrame:
    """Đọc một bảng trong ket_qua/ (csv hoặc parquet)."""
    p = KET_QUA / ten
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, encoding="utf-8")


def doc_loi_suat_thang(ten: str = "loi_suat_thang.parquet") -> pd.DataFrame:
    """Bảng lợi suất đơn tháng (tháng × mã, gồm VNINDEX) do pipeline ghi; index là PeriodIndex."""
    d = pd.read_parquet(KET_QUA / ten)
    d.index = pd.PeriodIndex(d.pop("thang").astype(str), freq="M")
    return d.astype("float64")
