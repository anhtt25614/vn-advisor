"""WEB VN-ADVISOR (Streamlit), 8 trang.

Web chỉ ĐỌC data/ và ket_qua/ (do tai_du_lieu.py và chay_pipeline.py tạo) và gọi CÙNG bộ hàm trong loi/;
chỉ tính nhẹ: lọc, tối ưu vài chục mã, hồi quy một mã, kiểm thử walk-forward có cache theo mã băm cấu hình.
Chạy:  .venv\\Scripts\\python.exe -m streamlit run app.py
"""
import io
import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from loi import chi_so as cs
from loi import danh_muc as dm
from loi import hoi_dap as hd
from loi import khuyen_nghi as kn
from loi import kien_thuc as ktt
from loi import kiem_thu as kt
from loi import loc
from loi.du_lieu import KET_QUA, doc_cau_hinh, doc_danh_sach, doc_gia, doc_loi_suat_thang, doc_metadata

NAVY, CAM, DO, XAM, XANH, VANG = "#03296B", "#F05A22", "#C00000", "#8A94A6", "#1E8E3E", "#E0A800"
MAU = [NAVY, CAM, "#2E86AB", XANH, "#7B2D8E", VANG, DO, XAM, "#17BECF", "#8C564B"]
TRANG = ["0 · Giới thiệu & Phương pháp", "1 · Dữ liệu & Chất lượng", "2 · Tra cứu mã", "3 · Bộ lọc cổ phiếu",
         "4 · Danh mục tối ưu", "5 · Kiểm thử", "6 · Dự báo & Khuyến nghị", "7 · Hỏi đáp"]
BUOC_TAB = {  # (bước phương pháp, khâu trong quy trình đầu tư)
    0: ("Toàn bộ 7 bước", "Toàn bộ quy trình: Phân tích cơ bản → … → Web/robot khuyến nghị"),
    1: ("Bước 1 · Dữ liệu & kiểm tra chất lượng", "Đầu vào của Phân tích cơ bản"),
    2: ("Bước 2 · Phân tích cơ bản & rủi ro từng mã", "Phân tích cơ bản → Phân tích kỹ thuật"),
    3: ("Bước 3–4 · Sàng lọc, xếp hạng & chọn N mã", "Triết lý đầu tư"),
    4: ("Bước 5 · Ước lượng tham số & tối ưu danh mục", "Mô hình & chiến lược"),
    5: ("Bước 6 · Kiểm thử: dữ liệu học → dữ liệu mới", "Lời vs Lỗ"),
    6: ("Bước 7 · Khuyến nghị (dự báo chỉ tham khảo)", "Kết hợp mô hình predict → Web/robot khuyến nghị"),
    7: ("Hỏi đáp trên kết quả 7 bước", "Web/robot khuyến nghị"),
}

st.set_page_config(page_title="VN-Advisor", page_icon="📈", layout="wide")
st.markdown(f"""<style>
h1, h2, h3 {{ color: {DO}; }}
.bang-ten {{ background: {NAVY}; color: white; padding: 14px 20px; border-radius: 8px; border-left: 8px solid {CAM}; margin-bottom: 8px; }}
.bang-ten h1 {{ color: white; margin: 0 0 4px 0; font-size: 1.6rem; }}
.dau-tab {{ background: #FFF4EE; border-left: 5px solid {CAM}; padding: 6px 12px; border-radius: 4px; margin-bottom: 10px; font-size: .92rem; }}
.kpi {{ background: white; border: 1px solid #E3E6EC; border-top: 4px solid {NAVY}; border-radius: 8px; padding: 10px 12px; height: 100%; }}
.kpi .nhan {{ color: {XAM}; font-size: .8rem; }} .kpi .so {{ color: {NAVY}; font-size: 1.35rem; font-weight: 700; }}
.kpi .phu {{ color: #555; font-size: .78rem; }}
.hh {{ display: inline-block; padding: 2px 10px; border-radius: 12px; color: white; font-weight: 700; font-size: .85rem; }}
.cach-doc {{ color: #444; font-size: .85rem; background: #F4F5F7; border-left: 3px solid {NAVY}; padding: 4px 10px; margin: -6px 0 12px 0; }}
.mien-tru {{ color: {XAM}; font-size: .82rem; border-top: 1px solid #ddd; margin-top: 24px; padding-top: 6px; }}
/* ---- trang 0: hero, mục có số, thẻ triết lý, thẻ bước ---- */
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #0B3F91 70%, #1557B0 100%); color: white; border-radius: 14px;
        padding: 26px 30px 22px 30px; margin-bottom: 14px; border-bottom: 6px solid {CAM}; }}
.hero h1 {{ color: white; margin: 2px 0 6px 0; font-size: 2.0rem; line-height: 1.2; }}
.hero-nhan {{ color: #FFD2BF; font-size: .82rem; letter-spacing: .06em; text-transform: uppercase; font-weight: 600; }}
.hero-phu {{ color: #D9E3F5; font-size: .95rem; }}
.hero-tl {{ margin-top: 16px; font-size: 1.25rem; font-weight: 700; }}
.hero-the {{ background: {CAM}; color: white; border-radius: 6px; padding: 3px 10px; font-size: .78rem; letter-spacing: .05em;
             margin-right: 10px; vertical-align: middle; }}
.hero-cau {{ color: #EEF3FB; font-size: 1.0rem; margin-top: 6px; max-width: 1050px; }}
.muc {{ display: flex; align-items: center; gap: 12px; font-size: 1.35rem; font-weight: 700; color: {NAVY}; margin: 26px 0 4px 0; }}
.so-muc {{ background: {CAM}; color: white; border-radius: 50%; width: 34px; height: 34px; display: inline-flex; align-items: center;
           justify-content: center; font-size: 1.05rem; flex-shrink: 0; }}
.muc-phu {{ color: #555; font-size: .92rem; margin: 0 0 10px 46px; }}
.the-tl {{ background: white; border: 1px solid #E3E6EC; border-left: 5px solid {NAVY}; border-radius: 10px; padding: 12px 14px;
           margin-bottom: 12px; min-height: 250px; box-shadow: 0 1px 3px rgba(3,41,107,.06); }}
.the-so {{ color: {CAM}; font-weight: 800; font-size: 1.4rem; line-height: 1; }}
.the-ten {{ color: {NAVY}; font-weight: 700; font-size: 1.02rem; margin: 4px 0 6px 0; }}
.the-lam {{ color: #333; font-size: .88rem; }}
.the-ly {{ color: {XAM}; font-size: .8rem; margin-top: 6px; font-style: italic; }}
.khong-lam {{ background: #FFF4EE; border: 1px dashed {CAM}; border-radius: 8px; padding: 8px 14px; font-size: .9rem; }}
.the-buoc {{ background: #F7F9FC; border: 1px solid #E3E6EC; border-left: 5px solid {CAM}; border-radius: 10px; padding: 8px 14px;
             margin-bottom: 2px; }}
.buoc-dau {{ color: {NAVY}; font-weight: 700; font-size: 1.0rem; display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }}
.buoc-so {{ background: {NAVY}; color: white; border-radius: 50%; min-width: 26px; height: 26px; display: inline-flex; align-items: center;
            justify-content: center; font-size: .85rem; }}
.buoc-vs {{ color: #333; font-size: .9rem; margin-top: 4px; }}
.buoc-nt {{ color: {CAM}; font-size: .82rem; font-weight: 600; }}
.ghi-chu-kq {{ color: #444; font-size: .88rem; background: #F4F5F7; border-left: 4px solid {DO}; padding: 6px 12px; margin-top: 10px; border-radius: 4px; }}
.the-ap-dung {{ background: #EEF3FB; border-radius: 10px; padding: 10px 14px; font-size: .9rem; margin-bottom: 10px; border-left: 5px solid {NAVY}; }}
/* ---- đầu mỗi trang: thanh 7 bước ---- */
.thanh-buoc {{ display: flex; gap: 4px; margin: 2px 0 8px 0; flex-wrap: wrap; }}
.tb {{ flex: 1 1 0; min-width: 92px; text-align: center; font-size: .74rem; padding: 5px 4px; border-radius: 6px; background: #EDEFF3; color: #666; }}
.tb.dang {{ background: {NAVY}; color: white; font-weight: 700; }}
.tb.xong {{ background: #DCE5F3; color: {NAVY}; }}
.vi-sao {{ background: #FFF4EE; border-left: 5px solid {CAM}; padding: 7px 12px; border-radius: 4px; margin-bottom: 12px; font-size: .92rem; }}
/* thanh chọn trang dạng nút bo tròn */
[data-testid="stRadioGroup"] {{ gap: 6px; flex-wrap: wrap; }}
[data-testid="stRadioOption"] {{ background: #EEF1F6; border-radius: 18px; padding: 4px 12px; }}
[data-testid="stRadioOption"][data-selected="true"] {{ background: {NAVY}; }}
[data-testid="stRadioOption"][data-selected="true"] p {{ color: white !important; font-weight: 700; }}
/* Mọi tham số là ô người dùng tự gõ số: ẩn nút −/+ của ô số */
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {{ display: none !important; }}
input[type=number]::-webkit-inner-spin-button, input[type=number]::-webkit-outer-spin-button {{ -webkit-appearance: none; margin: 0; }}
input[type=number] {{ -moz-appearance: textfield; }}
</style>""", unsafe_allow_html=True)


# ============================================================ đọc dữ liệu (cache)
@st.cache_data
def cau_hinh() -> dict:
    return doc_cau_hinh()


@st.cache_data
def kq(ten: str) -> pd.DataFrame:
    """Một bảng csv trong ket_qua/ (bảng rỗng nếu chưa có)."""
    p = KET_QUA / ten
    return pd.read_csv(p, encoding="utf-8") if p.exists() else pd.DataFrame()


@st.cache_data
def kq_json(ten: str) -> dict:
    p = KET_QUA / ten
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def metadata() -> dict:
    return doc_metadata()


@st.cache_data
def danh_sach() -> pd.DataFrame:
    return doc_danh_sach()


@st.cache_resource
def loi_suat() -> pd.DataFrame:
    """Lợi suất đơn tháng (tháng × mã, gồm VNINDEX); dùng chung, không sao chép."""
    return doc_loi_suat_thang()


@st.cache_resource
def dac_trung_theo_thang() -> dict:
    """Bảng đặc trưng theo thời điểm, tách theo tháng (dùng cho lọc và kiểm thử trên web)."""
    d = pd.read_parquet(KET_QUA / "dac_trung_thang.parquet")
    d["thang"] = pd.PeriodIndex(d["thang"], freq="M")
    d["la_tai_chinh"] = d["la_tai_chinh"].fillna(False).astype(bool)
    return {t: g.reset_index(drop=True) for t, g in d.groupby("thang")}


@st.cache_data
def gia_ma(ma: str) -> pd.DataFrame:
    return doc_gia(cac_ma=[ma]).sort_values("ngay")


@st.cache_data
def gia_cuoi(cac_ma: tuple) -> pd.DataFrame:
    """Giá đóng cửa THẬT phiên gần nhất của các mã (kèm ngày)."""
    return doc_gia(cac_ma=list(cac_ma)).sort_values("ngay").groupby("ma")[["ngay", "close"]].last()


@st.cache_resource
def kho_chatbot() -> hd.Kho:
    return hd.Kho(cau_hinh())


def ma_bi_chan() -> set:
    return set(kq_json("tom_tat.json").get("chat_luong", {}).get("ma_bi_chan", []))


def thang_bi_chan() -> dict:
    """{mã: tháng đầu tiên lộ lỗi giá}: kiểm thử tại tháng t chỉ chặn mã đã lộ lỗi trước t."""
    return {m: pd.Period(t, "M") for m, t in kq_json("tom_tat.json").get("chat_luong", {}).get("thang_bi_chan", {}).items()}


def thang_hien_tai() -> pd.Period:
    return max(dac_trung_theo_thang())


# ============================================================ tiện ích hiển thị
def pct(x, d: int = 1) -> str:
    return "–" if x is None or pd.isna(x) else f"{x * 100:.{d}f}%".replace(".", ",")


def so(x, d: int = 2) -> str:
    return "–" if x is None or pd.isna(x) else f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def ty(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{so(x / 1e9, 2)} tỷ đồng"


TEN_COT = {  # tên cột trong tệp kết quả -> nhãn hiển thị
    "ma": "Mã", "ten": "Tên doanh nghiệp", "san": "Sàn", "nganh_cap1": "Ngành", "nam": "Năm", "thang": "Tháng", "tang": "Tầng", "so_ma": "Số mã",
    "ghi_chu": "Ghi chú", "buoc": "Bước", "so_dong": "Số dòng", "tep": "Tệp", "nguon": "Nguồn", "nhom": "Nhóm", "kiem_tra": "Phép kiểm tra",
    "so_kiem": "Số kiểm", "so_loi": "Số lỗi", "muc_do": "Mức độ", "ma_lien_quan": "Mã liên quan", "chi_tiet": "Chi tiết", "quyet_dinh": "Cách xử lý",
    "anh_huong": "Ảnh hưởng", "chi_tieu": "Chỉ tiêu", "lech_tuong_doi": "Lệch tương đối", "khop": "Khớp", "loai_nguon": "Loại nguồn",
    "cach_xu_ly": "Cách xử lý", "cagr": "Lợi suất/năm", "cagr_moi": "Lợi suất/năm, dữ liệu mới", "sharpe": "Sharpe", "sharpe_moi": "Sharpe, dữ liệu mới",
    "sut_giam_moi": "Sụt giảm lớn nhất, dữ liệu mới", "cagr_toan_ky": "Lợi suất/năm, toàn kỳ", "sharpe_toan_ky": "Sharpe, toàn kỳ",
    "sut_giam_toan_ky": "Sụt giảm lớn nhất, toàn kỳ", "t_moi": "t, dữ liệu mới", "cagr_moi_khong_m": "Lợi suất/năm, dữ liệu mới, không có M",
    "t_moi_khong_m": "t, không có M", "sharpe_moi_khong_m": "Sharpe, không có M", "sut_giam_moi_khong_m": "Sụt giảm, không có M",
    "cagr_toan_ky_khong_m": "Lợi suất/năm, toàn kỳ, không có M", "sharpe_toan_ky_khong_m": "Sharpe, toàn kỳ, không có M",
    "sut_giam_toan_ky_khong_m": "Sụt giảm, toàn kỳ, không có M", "bien_the": "Biến thể", "so_ky_khong_co_ma": "Số kỳ không có mã", "so_ma_tb": "Số mã bình quân",
    "sut_giam_lon_nhat": "Sụt giảm lớn nhất", "do_lech_nam": "Độ lệch chuẩn/năm", "tong_loi_suat": "Tổng lợi suất", "so_thang": "Số tháng",
    "chien_luoc": "Chiến lược", "giai_doan": "Giai đoạn", "tu": "Từ", "den": "Đến", "t_nw_vuot_troi": "t Newey-West", "p_nw_vuot_troi": "p Newey-West",
    "vuot_troi_tb_thang": "Vượt VN-Index bình quân tháng", "alpha_nam": "Alpha/năm", "p_alpha": "p của alpha", "beta": "Beta", "vong_quay_nam": "Vòng quay/năm",
    "pha": "Giai đoạn", "phi": "Phí", "sai_lech": "Sai lệch", "trang_thai": "Trạng thái", "ty_trong": "Tỷ trọng", "ty_trong_muc_tieu": "Tỷ trọng mục tiêu",
    "ty_trong_thuc": "Tỷ trọng thực", "ty_trong_tien": "Tỷ trọng tiền", "gia": "Giá (đồng)", "so_cp": "Số cổ phiếu", "gia_tri": "Giá trị (đồng)",
    "ngay_gia": "Ngày lấy giá", "gtgd_60_ty": "GTGD 60 phiên (tỷ)", "gtgd_60": "GTGD 60 phiên (đồng)", "so_phien_can_mua": "Số phiên cần mua (GIẢ ĐỊNH)",
    "mu_nam": "Lợi suất kỳ vọng/năm", "sigma_nam": "Độ lệch chuẩn/năm", "dong_gop_rui_ro": "Đóng góp rủi ro", "sharpe_can_bien": "Sharpe cận biên",
    "tuong_quan_phan_con_lai": "Tương quan với phần còn lại", "rang_buoc_cham": "Ràng buộc chạm", "loi_suat": "Lợi suất kỳ vọng", "do_lech": "Độ lệch chuẩn",
    "so_ma_hieu_dung": "Số mã hiệu dụng", "ty_so_da_dang_hoa": "Tỷ số đa dạng hoá", "diem_xep_hang": "Điểm xếp hạng", "fscore_9": "F-Score (/9)",
    "roe_tb5": "ROE bình quân 5 năm", "roe_min5": "ROE năm thấp nhất", "no_tren_ts": "Nợ/tổng tài sản", "sigma_roa_phan_vi": "Phân vị σROA",
    "khuyen_nghi": "Khuyến nghị", "ly_do": "Lý do", "ly_do_loai": "Lý do bị loại", "so_qs": "Số quan sát", "ls_tb": "Lợi suất bình quân", "ls_trung_vi": "Lợi suất trung vị",
    "ls_sau": "Lợi suất năm sau", "chenh_cao_thap": "Chênh cao − thấp", "t_welch": "t Welch", "p_welch": "p Welch", "nam_bctc": "Năm BCTC",
    "nhan": "Con số", "chuoi": "Giá trị", "giao_dich": "Giao dịch", "vong_quay": "Vòng quay", "cong_tac_m": "Công tắc M", "chi_phi": "Chi phí",
    "so_tin_hieu": "Số tín hiệu", "diem": "Điểm", "sigma_roa": "σROA", "sigma_roa_trung_vi_nam": "Trung vị σROA trong năm", "so_tieu_chi_dat": "Số tiêu chí đạt"}


COT_PHAN_TRAM = {"roe_tb5", "roe_min5", "no_tren_ts", "ls_tb", "ls_trung_vi", "ls_sau", "chenh_cao_thap", "ty_trong", "chenh_dat_khong_dat", "alpha_nam_trung_vi"}


def hien_bang(df, **k):
    """st.dataframe với nhãn cột tiếng Việt, số có dấu phân cách, tỷ lệ hiện phần trăm (không đổi dữ liệu)."""
    goc = getattr(df, "data", df)
    nhan = {c: TEN_COT[c] for c in goc.columns if c in TEN_COT}
    if isinstance(df, pd.DataFrame):
        for c in goc.select_dtypes("number").columns:
            if c in COT_PHAN_TRAM:
                nhan[c] = st.column_config.NumberColumn(TEN_COT.get(c, c), format="percent")
            elif c != "nam" and goc[c].abs().max() >= 1000:
                nhan[c] = st.column_config.NumberColumn(TEN_COT.get(c, c), format="localized")
    nhan.update(k.pop("column_config", {}))
    return st.dataframe(df, column_config=nhan, **k)


def kpi(cot, nhan: str, gia_tri: str, phu: str = "") -> None:
    cot.markdown(f'<div class="kpi"><div class="nhan">{nhan}</div><div class="so">{gia_tri}</div><div class="phu">{phu}</div></div>',
                 unsafe_allow_html=True)


def huy_hieu(k: str) -> str:
    """Huy hiệu Mua/Giữ/Tránh LUÔN kèm chữ."""
    mau = {"Mua": XANH, "Giữ": VANG, "Tránh": DO}.get(k, XAM)
    return f'<span class="hh" style="background:{mau}">{k}</span>'


def cach_doc(txt: str) -> None:
    st.markdown(f'<div class="cach-doc"><b>Cách đọc:</b> {txt}</div>', unsafe_allow_html=True)


def de_hieu(txt: str) -> None:
    """Giải thích dễ hiểu (bật/tắt ở thanh bên)."""
    if st.session_state.get("de_hieu", True):
        st.info("💡 " + txt)


def dau_tab(i: int) -> None:
    """Đầu mỗi trang: thanh 7 bước (bước đang xem tô đậm), tên bước, khâu trong quy trình đầu tư và 'Vì sao làm bước này'."""
    pp, gv = BUOC_TAB[i]
    if 0 < i < 7:
        buoc = [k for k, b in enumerate(ktt.BAY_BUOC) if b["tab"] == i]
        o = "".join(f'<div class="tb {"dang" if k in buoc else ("xong" if k < min(buoc) else "")}">{k + 1}. {b["ten"]}</div>'
                    for k, b in enumerate(ktt.BAY_BUOC))
        st.markdown(f'<div class="thanh-buoc">{o}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="dau-tab"><b>Bước phương pháp:</b> {pp} &nbsp;·&nbsp; <b>Khâu trong quy trình đầu tư:</b> {gv}</div>',
                unsafe_allow_html=True)
    if 0 < i < 7:
        tl = cau_hinh()["du_an"]["triet_ly"]["nguyen_tac"]
        b = ktt.BAY_BUOC[buoc[0]]
        st.markdown(f'<div class="vi-sao"><b>Vì sao làm bước này?</b> {" ".join(ktt.BAY_BUOC[k]["vi_sao"] for k in buoc)} '
                    f'<i>(nguyên tắc {b["nguyen_tac"]} của triết lý: {tl[b["nguyen_tac"] - 1][0]})</i></div>', unsafe_allow_html=True)


def mien_tru() -> None:
    ch = cau_hinh()
    st.markdown(f'<div class="mien-tru">⚠️ {ch["du_an"]["canh_bao"]} {ch["du_an"]["dieu_kien_du_lieu"]}</div>', unsafe_allow_html=True)


def bo_cuc(fig: go.Figure, cao: int = 380) -> go.Figure:
    fig.update_layout(height=cao, margin=dict(l=10, r=10, t=36, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(size=13), legend=dict(orientation="h", y=-0.22), colorway=MAU)
    fig.update_xaxes(gridcolor="#eee")
    fig.update_yaxes(gridcolor="#eee")
    return fig


def tai_bang(df: pd.DataFrame, ten: str, khoa: str, excel: bool = False) -> None:
    """Nút tải CSV (và Excel nếu cần)."""
    c1, c2 = st.columns([1, 1])
    c1.download_button("⬇️ CSV", df.to_csv(index=False).encode("utf-8-sig"), file_name=f"{ten}.csv", mime="text/csv", key=f"csv_{khoa}")
    if excel:
        b = io.BytesIO()
        df.to_excel(b, index=False)
        c2.download_button("⬇️ Excel", b.getvalue(), file_name=f"{ten}.xlsx", key=f"xlsx_{khoa}",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def nhay_toi(i: int) -> None:
    st.session_state["trang"] = TRANG[i]


# ============================================================ trạng thái cấu hình (bộ lọc + danh mục)
KHOA_DM = ["muc_tieu", "che_do_mu", "lambda_thu_hep", "che_do_sigma", "san", "tran", "tran_nganh", "von_dau_tu"]


def dat_widget_theo_cfg(cfg: dict) -> None:
    """Ghi giá trị cấu hình vào các ô nhập (dùng cho Đặt lại mặc định / Nạp cấu hình)."""
    s = st.session_state
    for san in ["HOSE", "HNX", "UPCOM"]:
        s[f"san_{san}"] = san in cfg["dieu_kien"]["san"]
    s["dk_gtgd"] = cfg["dieu_kien"]["gtgd_toi_thieu"] / 1e9
    s["dk_thang"] = int(cfg["dieu_kien"]["so_thang_toi_thieu"])
    s["so_ma"] = int(cfg["so_ma"])
    for k, v in cfg["chi_so"].items():
        s[f"bat_{k}"] = bool(v["bat"])
        s[f"ts_{k}"] = float(v["trong_so"])
        if isinstance(v["gia_tri"], list):
            s[f"gt_{k}"], s[f"gt2_{k}"] = float(v["gia_tri"][0]), float(v["gia_tri"][1])
        else:
            s[f"gt_{k}"] = float(v["gia_tri"])


def khoi_tao_trang_thai() -> None:
    s = st.session_state
    if "da_khoi_tao" in s:
        return
    ch = cau_hinh()
    dat_widget_theo_cfg(loc.cau_hinh_mac_dinh(ch))
    p = ch["danh_muc"]
    for k in KHOA_DM:
        s[f"dm_{k}"] = p[k] if p[k] is not None else 0.0
    for k in ["lambda_thu_hep", "san", "tran", "tran_nganh"]:
        s[f"dm_{k}"] = float(s[f"dm_{k}"])
    s["dm_von_dau_tu"] = float(p["von_dau_tu"]) / 1e9
    s["da_thu"] = set()
    s["chat"] = []
    s["ngu_canh"] = {}
    s["de_hieu"] = True
    s["da_khoi_tao"] = True


def cfg_hien_tai() -> dict:
    """Đọc cấu hình lọc từ các ô nhập (không cắt giá trị)."""
    s, ch = st.session_state, cau_hinh()
    cfg = loc.cau_hinh_mac_dinh(ch)
    cfg["dieu_kien"] = {"san": [x for x in ["HOSE", "HNX", "UPCOM"] if s.get(f"san_{x}")],
                        "gtgd_toi_thieu": float(s["dk_gtgd"]) * 1e9, "so_thang_toi_thieu": int(s["dk_thang"])}
    cfg["so_ma"] = int(s["so_ma"])
    for c in loc.so_dang_ky(ch):
        k = c["id"]
        g = [float(s[f"gt_{k}"]), float(s[f"gt2_{k}"])] if c["huong"] == "khoang" else float(s[f"gt_{k}"])
        cfg["chi_so"][k] = {"bat": bool(s[f"bat_{k}"]), "gia_tri": g, "trong_so": float(s[f"ts_{k}"])}
    return cfg


def pdm_hien_tai() -> dict:
    """Tham số danh mục từ các ô nhập."""
    s = st.session_state
    p = dict(cau_hinh()["danh_muc"])
    for k in KHOA_DM:
        p[k] = s[f"dm_{k}"]
    p["von_dau_tu"] = float(s["dm_von_dau_tu"]) * 1e9
    p["tran_nganh"] = float(p["tran_nganh"]) if p["tran_nganh"] else None
    p["san"], p["tran"], p["lambda_thu_hep"] = float(p["san"]), float(p["tran"]), float(p["lambda_thu_hep"])
    return p


@st.cache_data(show_spinner=False, max_entries=30)
def chay_loc(cfg_json: str) -> dict:
    """Chạy bộ lọc tháng hiện tại (cache theo cấu hình)."""
    return loc.chay_bo_loc(dac_trung_theo_thang()[thang_hien_tai()], cau_hinh(), json.loads(cfg_json), ma_bi_chan())


@st.cache_data(show_spinner=False, max_entries=20)
def chay_danh_muc(cac_ma: tuple, p_json: str) -> dict:
    p = json.loads(p_json)
    ls = loi_suat()
    nganh = danh_sach().set_index("ma")["nganh_cap1"].reindex(list(cac_ma)) if p.get("tran_nganh") else None
    return dm.xay_danh_muc(ls[list(cac_ma)], ls["VNINDEX"], cau_hinh()["rf"]["nam"], p, nganh)


# ============================================================ TAB 0
def tieu_de_muc(so_muc: str, chu: str, phu: str = "") -> None:
    """Tiêu đề một mục lớn có số thứ tự (để người đọc thấy rõ luồng đi)."""
    st.markdown(f'<div class="muc"><span class="so-muc">{so_muc}</span>{chu}</div>'
                + (f'<div class="muc-phu">{phu}</div>' if phu else ""), unsafe_allow_html=True)


def tab_gioi_thieu() -> None:
    ch, tt, meta = cau_hinh(), kq_json("tom_tat.json"), metadata()
    da, tl = ch["du_an"], ch["du_an"]["triet_ly"]
    st.markdown(
        f'<div class="hero"><div class="hero-nhan">{da["nhom"]} · {da["hoc_phan"]}</div>'
        f'<h1>{da["ten"]}</h1><div class="hero-phu">{da["phu_de"]}</div>'
        f'<div class="hero-tl"><span class="hero-the">TRIẾT LÝ ĐẦU TƯ</span>{tl["ten"]}</div>'
        f'<div class="hero-cau">{tl["cau_ngan"]}</div></div>', unsafe_allow_html=True)
    dau_tab(0)
    so_san = meta.get("so_ma_theo_san", {})
    tong = sum(v["tong"] for v in so_san.values())
    huy = sum(v.get("da_huy", 0) for v in so_san.values())
    l = tt.get("loc", {})
    tang = list(l.get("tang", {}).values())
    du = tang[5] if len(tang) > 5 else None

    # ---- 1. Triết lý
    tieu_de_muc("1", "Triết lý: ứng dụng tin vào điều gì",
                "Mọi bước phân tích phía sau đều suy ra từ 6 nguyên tắc này. Đọc phần này trước để hiểu vì sao app làm như vậy.")
    cols = st.columns(3)
    for i, (ten, lam, ly) in enumerate(tl["nguyen_tac"]):
        cols[i % 3].markdown(f'<div class="the-tl"><div class="the-so">{i + 1}</div><div class="the-ten">{ten}</div>'
                             f'<div class="the-lam">{lam}</div><div class="the-ly">Cơ sở: {ly}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<div class="khong-lam"><b>App KHÔNG làm:</b> {tl["khong_lam"]}</div>', unsafe_allow_html=True)

    # ---- 2. Luồng 7 bước
    tieu_de_muc("2", "Từ triết lý đến khuyến nghị: 7 bước phân tích",
                "Mỗi thẻ ghi bước đó thực hiện nguyên tắc nào và vì sao cần. Bấm nút để mở đúng trang.")
    for k, b in enumerate(ktt.BAY_BUOC):
        c1, c2 = st.columns([5, 1], vertical_alignment="center")
        c1.markdown(f'<div class="the-buoc"><div class="buoc-dau"><span class="buoc-so">{k + 1}</span>{b["ten"]}'
                    f'<span class="buoc-nt">(nguyên tắc {b["nguyen_tac"]}: {tl["nguyen_tac"][b["nguyen_tac"] - 1][0]})</span></div>'
                    f'<div class="buoc-vs"><b>Vì sao:</b> {b["vi_sao"]}</div></div>', unsafe_allow_html=True)
        c2.button(f"Trang {b['tab']} →", key=f"so_do_{k}", on_click=nhay_toi, args=(b["tab"],), width="stretch")
    st.caption("Dữ liệu → Phân tích từng mã → Sàng lọc → Xếp hạng N mã → Tối ưu danh mục → Kiểm thử học/mới → Khuyến nghị & lệnh mua.")

    # ---- 3. Kết quả chính
    tieu_de_muc("3", "Kết quả chính (số thật, kể cả kết quả chưa tốt)")
    k = st.columns(4)
    kpi(k[0], "Danh sách cổ phiếu ban đầu", so(tong, 0), f"mã HOSE + HNX + UPCoM, gồm {so(huy, 0)} mã đã huỷ niêm yết")
    kpi(k[1], "Nhóm đủ điều kiện phân tích", so(du, 0) if du is not None else "–", f"tháng {l.get('thang', '')}, ngưỡng mặc định")
    hq = kq("kiem_thu_hieu_qua.csv")
    if len(hq):
        h = hq.set_index(["pha", "chien_luoc"])
        a, v = h.loc[("Dữ liệu mới (> mốc cắt)", "Cấu hình hiện tại"), "cagr"], h.loc[("Dữ liệu mới (> mốc cắt)", "VN-Index"), "cagr"]
        kpi(k[2], "Lợi suất/năm trên dữ liệu mới (MÔ PHỎNG)", pct(a), f"VN-Index {pct(v)}; chênh lệch chưa có ý nghĩa thống kê")
    m = tt.get("robot", {}).get("cong_tac_m", {})
    kpi(k[3], "Công tắc thị trường M (nguyên tắc 4)", "BẬT" if m.get("bat") else "TẮT",
        f"VN-Index {so(m.get('vnindex'))} vs MA{ch['khuyen_nghi']['ma_thang_cong_tac']} {so(m.get('ma'))}"
        + ("" if m.get("bat") else " → tạm dừng lệnh Mua mới"))
    dn = kq("do_nhay_nguong.csv")
    if len(dn) and len(hq):
        th = dn[dn["nhom"] == "Tháng chọn lại mã"]["cagr_moi"]
        st.markdown(f'<div class="ghi-chu-kq"><b>Đọc con số {pct(a)} cho đúng:</b> cùng bộ lọc này, nếu chọn mã vào tháng khác tháng '
                    f'{ch["kiem_thu"]["thang_tai_can_bang"]} thì lợi suất trên dữ liệu mới chỉ từ {pct(th.min())} đến {pct(th.max())}/năm, và {int((th <= v).sum())}/{len(th)} tháng '
                    'không hơn VN-Index. Phần vượt tập trung vào các năm 2021, 2022 và 2024. Xem trang 5.</div>', unsafe_allow_html=True)
    fs = tt.get("kiem_chung_fscore", {})
    st.markdown(f'<div class="ghi-chu-kq">Kết quả chưa tốt cũng được công bố: F-Score cao không cho lợi suất năm sau cao hơn F-Score thấp '
                f'(tương quan hạng {so(fs.get("spearman"), 3) if fs.get("spearman") is not None else "–"}); '
                'mô hình dự báo học máy không hơn phương án ngây thơ; chênh lệch so với VN-Index chưa có ý nghĩa thống kê. '
                'Chi tiết ở trang 5 và 6.</div>', unsafe_allow_html=True)

    # ---- 4. Dùng thế nào trong thực tế
    tieu_de_muc("4", "Ứng dụng học thuật vào thực tế: ai dùng, dùng thế nào")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown(
            f"- **LÀM GÌ:** giúp chọn một nhóm cổ phiếu niêm yết Việt Nam để **nắm giữ dài hạn** bằng quy trình kiểm chứng được: "
            f"sàng lọc **toàn bộ {so(tong, 0)} mã** HOSE, HNX, UPCoM (gồm {so(huy, 0)} mã đã huỷ niêm yết) theo chỉ số tài chính và rủi ro → "
            "xây **danh mục tối ưu Markowitz** → **kiểm thử** trên dữ liệu quá khứ rồi dữ liệu mới.\n"
            "- **KỸ THUẬT DÙNG ĐỂ KHUYẾN NGHỊ:** lọc chất lượng F-Score (Piotroski, 2000) và 4 tiêu chí Buffett định lượng "
            "(ROE bình quân 5 năm, ROE năm thấp nhất, nợ/tổng tài sản, σROA; nguyên tắc Hagstrom, 2013); "
            "F-Score vừa là ngưỡng chặn vừa góp vào điểm xếp hạng; "
            "rủi ro CAPM (Sharpe, 1964); tối ưu Markowitz (1952) với μ thu hẹp và Σ Ledoit-Wolf (Ledoit & Wolf, 2004); kiểm thử walk-forward; "
            "robot luật cố định 6 điều kiện, trong đó có công tắc thị trường M.\n"
            "- **DÀNH CHO AI:** nhà đầu tư cá nhân dài hạn (giữ từ 1 năm), sinh viên/học viên muốn hiểu quy trình. "
            "**KHÔNG dành cho:** lướt sóng, giao dịch trong ngày, người cần lệnh thời gian thực hay lời khuyên cá nhân hoá.\n"
            f"- **CAM KẾT:** số liệu thật có nguồn ({meta.get('nguon_tom_tat', '')}) tải ngày {str(meta.get('thoi_diem_tai', ''))[:10]}; "
            "kết quả xấu vẫn công bố; **không phải khuyến nghị đầu tư**.")
    with c2:
        st.markdown(f'<div class="the-ap-dung"><b>Lịch dùng thực tế</b><br>{tl["ap_dung_thuc_te"]}</div>', unsafe_allow_html=True)
        st.markdown("**Dùng trong 3 bước**")
        for i, t in enumerate(ktt.HUONG_DAN[:3], 1):
            st.markdown(f"**{i}.** {t.split('– ', 1)[-1]}")

    # ---- 5. Chi tiết phương pháp
    tieu_de_muc("5", "Vì sao tin phương pháp này: chi tiết từng bước")
    de_hieu("Mỗi bước dưới đây ghi rõ: dùng dữ liệu gì, làm thế nào, công thức, tham số mặc định đang dùng, dựa trên lý thuyết nào và "
            "giới hạn ở đâu. Không có bước nào là 'hộp đen'.")
    p = ktt.tham_so_bay_buoc(ch)
    for i, b in enumerate(ktt.BAY_BUOC, 1):
        with st.expander(f"Bước {i}: {b['ten']}", expanded=False):
            st.markdown(f"- **Vì sao:** {b['vi_sao']}\n- **Đầu vào:** {b['dau_vao']}\n- **Cách làm:** {b['cach_lam'].format(**p)}\n"
                        f"- **Công thức:** {b['cong_thuc']}\n- **Tham số mặc định:** {b['tham_so'].format(**p)}\n"
                        f"- **Cơ sở lý thuyết:** {b['ly_thuyet']}\n- **Giới hạn:** {b['gioi_han'].format(**p)}")
    dmt = tt.get("danh_muc", {})
    if "ty_le_se_tren_mu_trung_vi" in dmt:
        st.markdown(f"**Bằng chứng từ dữ liệu thật:** sai số chuẩn của lợi suất kỳ vọng ước từ {dmt.get('so_thang_uoc_luong')} tháng bằng "
                    f"**{pct(dmt['ty_le_se_tren_mu_trung_vi'], 0)}** giá trị ước (trung vị các mã trong danh mục) → cần thu hẹp μ (Michaud, 1989). "
                    f"Số điều kiện ma trận Σ: mẫu {so(dmt.get('so_dieu_kien_mau'), 1)} → Ledoit-Wolf {so(dmt.get('so_dieu_kien_lw'), 1)} "
                    "(càng nhỏ càng ổn định; Ledoit & Wolf, 2004). "
                    f"CAPM: {tt['capm']['so_alpha_y_nghia_tho']} mã có alpha p < 5% trước hiệu chỉnh (ngẫu nhiên kỳ vọng "
                    f"{so(tt['capm']['ky_vong_ngau_nhien_5pct'], 0)}), còn {tt['capm']['so_alpha_y_nghia_bh']} sau Benjamini-Hochberg.")
    # ---- 6. Căn cứ: kế thừa, ngưỡng, mốc thời gian (một nguồn với PPT, Word, báo cáo: cau_hinh.yaml du_an.can_cu)
    cc = da["can_cu"]
    tieu_de_muc("6", "Căn cứ: ngưỡng lấy từ đâu, vì sao chọn mốc thời gian",
                "Loại ngưỡng: A = nghiên cứu/quy định; B = mức dùng trong ví dụ thực hành của học phần; C = nhóm tự chọn, kèm lý do và độ nhạy.")
    st.markdown(f"**Phạm vi:** {cc['pham_vi']}")
    with st.expander("Căn cứ của từng ngưỡng mặc định", expanded=False):
        hien_bang(ktt.bang_can_cu_nguong(ch), width="stretch", hide_index=True)
        dn = kq("do_nhay_nguong.csv")
        if len(dn):
            st.markdown("**Độ nhạy (đổi một tham số mỗi lần, giữ nguyên phần còn lại; chỉ để công bố, không đổi mặc định).** "
                        "Nguồn: ket_qua/do_nhay_nguong.csv (phan_tich_bo_sung.py).")
            hien_bang(ktt.bang_do_nhay_gon(dn), width="stretch", hide_index=True)
    with st.expander("Vì sao chọn các mốc thời gian", expanded=False):
        hien_bang(ktt.bang_moc_thoi_gian(ch), width="stretch", hide_index=True)
    with st.expander("Đóng góp và tính mới (nói đúng mức)", expanded=False):
        st.markdown("\n".join(f"- {x}" for x in cc["dong_gop"]) + f"\n\n**Tính mới:** {cc['tinh_moi']}")
    st.markdown("**Tài liệu tham khảo:** Markowitz (1952); Sharpe (1964, 1966); Fama & French (1993); Jegadeesh & Titman (1993); "
                "Piotroski (2000); Michaud (1989); Ledoit & Wolf (2004); DeMiguel, Garlappi & Uppal (2009); Benjamini & Hochberg (1995); "
                "Newey & West (1987); Gu, Kelly & Xiu (2020); Hagstrom (2013); Chan (2009); Faber (2007); Jagannathan & Ma (2003); "
                "Jorion (1986); Statman (1987); Wilder (1978); Ho, Nguyen, Tran & Vo (2022); Phạm, Hoàng & Lê (2024); "
                "Shumway (1997); Shumway & Warther (1999); Thông tư 96/2020/TT-BTC.")


# ============================================================ TAB 1
def tab_du_lieu() -> None:
    dau_tab(1)
    st.header("Dữ liệu & Chất lượng")
    meta, tt = metadata(), kq_json("tom_tat.json")
    ch = cau_hinh()
    st.markdown(f"**Nguồn:** {meta.get('nguon_tom_tat', '')} · **Tải lúc:** {meta.get('thoi_diem_tai', '')} · "
                f"**Giá:** {meta.get('gia_dieu_chinh', '')} · **Dữ liệu giá tới:** {tt.get('thong_tin', {}).get('ngay_du_lieu_cuoi', '')}")
    st.caption(ch["du_an"]["dieu_kien_du_lieu"])
    so_san = meta.get("so_ma_theo_san", {})
    c = st.columns(len(so_san) or 1)
    for i, (san, v) in enumerate(so_san.items()):
        kpi(c[i], f"Sàn {san}", f"{so(v['tong'], 0)} mã", f"đang niêm yết {v.get('dang_niem_yet', '–')}, đã huỷ {v.get('da_huy', '–')}; "
                                                           f"có giá {v.get('co_gia', '–')}, có BCTC {v.get('co_bctc', '–')}")
    st.markdown(f"**Lãi suất phi rủi ro:** {pct(ch['rf']['nam'], 2)}/năm – {ch['rf']['nhan']} ({ch['rf']['nguon']}); phép thử độ nhạy ±1 điểm %.")
    sl = kq("kiem_thu_sai_lech.csv")
    if len(sl):
        r = sl[sl["sai_lech"].str.startswith("Sống sót")].iloc[0]
        st.warning(f"**Thiên lệch sống sót: {r['trang_thai']}.** {r['cach_xu_ly']}")

    st.subheader("Dòng chảy dữ liệu")
    dc = pd.DataFrame(tt.get("dong_chay", []))
    if len(dc):
        fig = go.Figure(go.Funnel(y=dc["buoc"], x=dc["so_ma"], marker_color=NAVY, textinfo="value"))
        st.plotly_chart(bo_cuc(fig, 360), width="stretch")
        cach_doc("Mỗi tầng là số mã còn lại sau một bước xử lý (cột so_dong trong bảng là số dòng dữ liệu).")
        hien_bang(dc, hide_index=True, width="stretch")
    st.subheader("Các tầng của nhóm cổ phiếu đủ điều kiện phân tích (ngưỡng mặc định)")
    hien_bang(kq("tang_du_dieu_kien.csv"), hide_index=True, width="stretch")
    st.caption("Đổi sàn, ngưỡng thanh khoản, số tháng ở tab 3 thì các tầng cập nhật ngay.")

    muc_so_ma_va_nhat_ky(tt)
    st.subheader("Kết quả kiểm tra chất lượng")
    cl = kq("chat_luong.csv")
    if len(cl):
        muc = st.multiselect("Mức độ", sorted(cl["muc_do"].dropna().unique()), default=sorted(cl["muc_do"].dropna().unique()))
        hien_bang(cl[cl["muc_do"].isin(muc)], hide_index=True, width="stretch")
        tai_bang(cl, "chat_luong", "cl")
    de_hieu("Lỗi nặng (ví dụ giá nhảy bất thường do chưa điều chỉnh, báo cáo không cân đối) thì mã/năm đó bị CHẶN khỏi phân tích, "
            "không tự điền bù. Lỗi nhẹ chỉ gắn cờ cảnh báo.")
    with st.expander("Tệp dữ liệu và mã băm SHA256"):
        f = pd.DataFrame([{"tep": k, **v} for k, v in meta.get("files", {}).items()])
        hien_bang(f, hide_index=True, width="stretch")
    loi_ = meta.get("ma_loi_chua_tai_duoc") or {}
    if loi_:
        st.caption(f"Mã chưa tải được ({len(loi_)}): " + ", ".join(list(loi_)[:60]))


def muc_so_ma_va_nhat_ky(tt: dict) -> None:
    """Đối chiếu số mã, tác động của xử lý dữ liệu tới kết quả, nhật ký lần chạy gần nhất."""
    st.subheader("Vì sao số mã thay đổi qua từng bước")
    hien_bang(kq("doi_chieu_so_ma.csv").rename(columns={"tang": "Tầng", "so_ma": "Số mã", "ghi_chu": "Ghi chú"}), hide_index=True, width="stretch")
    st.subheader("Xử lý dữ liệu ảnh hưởng thế nào tới kết quả kiểm thử")
    x, ng = kq("tac_dong_xu_ly_du_lieu.csv"), kq_json("bo_sung_phan_bien.json").get("ngung_giao_dich", {})
    if len(x):
        hien_bang(x[["cach_xu_ly", "cagr_moi", "sharpe_moi", "sut_giam_moi", "cagr_toan_ky"]].style.format(
            {"cagr_moi": "{:.1%}", "sharpe_moi": "{:.2f}", "sut_giam_moi": "{:.1%}", "cagr_toan_ky": "{:.1%}"}), hide_index=True, width="stretch")
        st.markdown(f"Tại mỗi lần chọn mã, chỉ những mã đã lộ lỗi trước tháng đó mới bị chặn. Trong dữ liệu có {ng.get('so_ma_ngung_giao_dich', 0)} mã ngừng "
                    f"giao dịch hẳn; số lần danh mục đang giữ một mã như vậy, hoặc một mã lộ lỗi giá, là **{len(ng.get('su_kien_khi_nam_giu', []))}**. "
                    "Vì vậy các cách xử lý ở bảng trên cho cùng kết quả với cấu hình mặc định; với cấu hình khác, mức lỗ giả định vẫn được áp dụng.")
    dc = kq("doi_chieu_bctc.csv")
    if len(dc):
        st.subheader("Đối chiếu báo cáo tài chính với số công bố")
        st.markdown(f"**{int(dc['khop'].sum())}/{len(dc)} con số khớp** (lệch không quá một đơn vị làm tròn của nguồn). PNJ đối chiếu với báo cáo hợp nhất đã kiểm "
                    "toán; các mã còn lại đối chiếu với số công ty công bố qua báo chí, chưa phải bản kiểm toán.")
        hien_bang(dc.assign(gia_tri=dc["gia_tri"] / 1e9, gia_tri_cong_bo=dc["gia_tri_cong_bo"] / 1e9).rename(
            columns={"gia_tri": "dữ liệu đang dùng (tỷ)", "gia_tri_cong_bo": "số công bố (tỷ)"}), hide_index=True, width="stretch",
            column_config={"duong_dan": st.column_config.LinkColumn("nguồn")})
    muc_doi_chieu_hoc_phan()
    with st.expander("Nhật ký lần chạy gần nhất (từng bước, thời gian, lỗi nếu có)"):
        p = KET_QUA / "nhat_ky_chay.txt"
        st.code(p.read_text(encoding="utf-8") if p.exists() else "Chưa có nhật ký.", language=None)
        st.caption("Chạy lại toàn bộ: chay_pipeline.py rồi phan_tich_bo_sung.py. Bước nào lỗi thì nhật ký ghi tên bước và dừng, web vẫn giữ kết quả lần trước.")


def muc_doi_chieu_hoc_phan() -> None:
    """So dữ liệu đang dùng với hai tệp dữ liệu học phần (doi_chieu_hoc_phan.py)."""
    d, j = kq("doi_chieu_hoc_phan.csv"), kq_json("doi_chieu_hoc_phan.json")
    if not len(d):
        return
    st.subheader("Đối chiếu với dữ liệu học phần")
    hien_bang(d.rename(columns={"dai_luong": "Đại lượng", "cach_tinh": "Cách tính", "ky": "Kỳ", "so_o": "Số ô so được", "so_khop": "Số ô khớp", "ty_le": "Tỷ lệ khớp"})
              .style.format({"Tỷ lệ khớp": "{:.1%}"}), hide_index=True, width="stretch")
    c = j["cagr_hoc"]
    st.markdown("Khớp nghĩa là lệch không quá 0,1 điểm phần trăm, hoặc 0,1% với đại lượng tính bằng đồng và số lần. Kiểm riêng tám mã cho thấy lợi suất lệch vì tệp học phần dùng giá chưa "
                f"điều chỉnh cổ tức, còn ứng dụng dùng giá đã điều chỉnh. Thay lợi suất của tệp học phần vào giai đoạn học thì danh mục đạt {pct(c['hoc_phan'])} mỗi năm "
                f"thay vì {pct(c['gia_dieu_chinh'])}. Rf bình quân 2016–2020 trong tệp là {pct(j['rf_bq_2016_2020'], 2)}/năm, trùng mức {pct(cau_hinh()['rf']['nam'], 2)} đang dùng.")


# ============================================================ TAB 2
def tab_tra_cuu() -> None:
    dau_tab(2)
    st.header("Tra cứu mã")
    ch, ds = cau_hinh(), danh_sach()
    nhan = (ds["ma"] + " – " + ds["ten"].fillna("") + " (" + ds["san"].fillna("") + ")").tolist()
    mac_dinh = int(np.flatnonzero(ds["ma"] == "FPT")[0]) if (ds["ma"] == "FPT").any() else 0
    chon = st.selectbox("Chọn mã (gõ để tìm)", nhan, index=mac_dinh, key="tra_cuu_ma")
    ma = chon.split(" – ")[0]
    r = ds.set_index("ma").loc[ma]
    ls = loi_suat()
    bang = kq("loc_hien_tai.csv").set_index("ma")
    knr = kq("khuyen_nghi.csv").set_index("ma")
    canh = []
    if r["san"] == "UPCOM":
        canh.append("UPCoM: dữ liệu có thể thưa")
    if ma in ma_bi_chan():
        canh.append("BỊ CHẶN bởi kiểm tra chất lượng")
    if ma in bang.index and bang.loc[ma, "gtgd_60"] < ch["dieu_kien_phan_tich"]["gtgd_toi_thieu"]:
        canh.append("thanh khoản dưới ngưỡng")
    if ma not in ls.columns:
        canh.append("không có lợi suất tháng")
    st.markdown(f"**{ma}** · {r['ten']} · sàn {r['san']} · ngành {r.get('nganh_cap1', '–')} · trạng thái {r.get('trang_thai', '–')}"
                + (" · **doanh nghiệp tài chính (không áp dụng F-Score/Buffett)**" if bool(r.get("la_tai_chinh")) else ""))
    if canh:
        st.warning("Cờ cảnh báo: " + "; ".join(canh))
    if ma in knr.index:
        x = knr.loc[ma]
        st.markdown(f"Khuyến nghị robot: {huy_hieu(x['khuyen_nghi'])} &nbsp; {x['ly_do']}", unsafe_allow_html=True)
        st.caption(kn.CANH_BAO)
    t1, t2, t3, t4, t5 = st.tabs(["Cơ bản & rủi ro", "Kỹ thuật", "CAPM & SML", "F-Score & Buffett", "Định giá FCFF/FCFE (MINH HOẠ)"])
    g = gia_ma(ma)
    with t1:
        tab_co_ban(ma, g, ls, ch)
    with t2:
        tab_ky_thuat(g, ch)
    with t3:
        tab_capm(ma, ls, ch)
    with t4:
        tab_ho_so_bctc(ma, r, ch)
    with t5:
        tab_dinh_gia()


def tab_co_ban(ma: str, g: pd.DataFrame, ls: pd.DataFrame, ch: dict) -> None:
    """Thanh khoản, rủi ro, TSSL đơn/log, kiểm định phi tuyến."""
    if len(g) == 0:
        st.info("Không có dữ liệu giá cho mã này.")
    else:
        tk = cs.thanh_khoan(g, ch["co_ban"]["so_phien_kl"])
        c = st.columns(4)
        kpi(c[0], "GTGD bình quân 20 phiên", ty(tk.get("gtgd_tb_20")), f"60 phiên: {ty(tk.get('gtgd_tb_60'))}")
        kpi(c[1], "KLGD bình quân 20 phiên", so(tk.get("klgd_tb_20"), 0), f"60 phiên: {so(tk.get('klgd_tb_60'), 0)}")
        kpi(c[2], "Tỷ lệ phiên có giao dịch (60)", pct(tk.get("ty_le_phien_co_gd_60")), "")
        kpi(c[3], "KL phiên tăng giá / tổng KL (60)", pct(tk.get("ty_le_kl_phien_tang_60_XAP_XI")), "XẤP XỈ – nguồn không có sổ lệnh")
        st.caption("Dư mua/dư bán: KHÔNG có dữ liệu (nguồn không cung cấp sổ lệnh).")
    if ma in ls.columns and ls[ma].notna().sum() >= 12:
        rr = cs.rui_ro_mot_ma(ls[ma], ch["co_ban"]["muc_tin_cay_var"], ch["co_ban"]["z_var"])
        c = st.columns(4)
        kpi(c[0], "Lợi suất bình quân năm", pct(rr["tb_nam"]), f"{rr['so_thang']} tháng")
        kpi(c[1], "Độ lệch chuẩn năm (×√12)", pct(rr["do_lech_nam"]), f"tháng {pct(rr['do_lech_thang'])}")
        kpi(c[2], "VaR 95% tháng", f"{pct(rr['var95_lich_su'])} / {pct(rr['var95_tham_so'])}", "lịch sử / tham số μ − 1,645σ")
        kpi(c[3], "Sụt giảm lớn nhất", pct(rr["sut_giam_toi_da"]), "")
        de_hieu(f"Khoảng 1 tháng trong 20 tháng, {ma} có thể lỗ hơn {pct(rr['var95_lich_su'])}. Người mua ở đỉnh từng lỗ tới "
                f"{pct(rr['sut_giam_toi_da'])}.")
        pt = cs.kiem_dinh_phi_tuyen(ls[ma], ls["VNINDEX"], cs.rf_thang(ch["rf"]["nam"]))
        if pt:
            st.markdown(f"**Tuyến tính hay phi tuyến?** Thêm (Rm − Rf)² vào CAPM: hệ số {so(pt['he_so_x2'], 3)} (p = {so(pt['p_x2'], 3)}); "
                        f"Ramsey RESET p = {so(pt['p_reset'], 3)} → "
                        f"{'có dấu hiệu PHI TUYẾN' if pt['p_reset'] < 0.05 else 'không bác bỏ quan hệ tuyến tính'} ở mức 5%.")
    st.markdown("**Tính tỷ suất sinh lời một giao dịch**")
    c = st.columns(6)
    gm = c[0].number_input("Giá mua (đồng)", value=50000.0, key="ts_mua")
    gb = c[1].number_input("Giá bán (đồng)", value=56000.0, key="ts_ban")
    pm = c[2].number_input("Phí mua (%)", value=0.15, key="ts_pm") / 100
    pb = c[3].number_input("Phí bán (%)", value=0.15, key="ts_pb") / 100
    th = c[4].number_input("Thuế bán (%)", value=0.1, key="ts_thue") / 100
    ct = c[5].number_input("Cổ tức (đồng/cp)", value=1000.0, key="ts_ct")
    if gm > 0 and gb > 0:
        st.markdown(f"TSSL đơn = **{pct(cs.tssl_don(gm, gb, pm, pb, th, ct), 2)}** (gồm phí, thuế, cổ tức) · "
                    f"TSSL log = **{pct(cs.tssl_log(gm, gb), 2)}** (chỉ giá)")
        de_hieu("Lợi suất ĐƠN dùng để báo cáo lời/lỗ thật (có phí, thuế, cổ tức) và cộng được giữa các mã trong danh mục. "
                "Lợi suất LOG cộng được theo thời gian (ví dụ +10% log rồi −10% log cộng lại bằng 0), hợp cho mô hình thống kê.")


def tab_ky_thuat(g: pd.DataFrame, ch: dict) -> None:
    if len(g) < 60:
        st.info("Không đủ dữ liệu giá ngày cho chỉ báo kỹ thuật.")
        return
    p = ch["ky_thuat"]
    k = cs.bang_ky_thuat(g, p).tail(500)
    fig = go.Figure()
    fig.add_scatter(x=k.index, y=k["close"], name="Giá đóng cửa", line=dict(color=NAVY))
    fig.add_scatter(x=k.index, y=k[f"ma{p['ma_ngan']}"], name=f"MA{p['ma_ngan']}", line=dict(color=CAM))
    fig.add_scatter(x=k.index, y=k[f"ma{p['ma_dai']}"], name=f"MA{p['ma_dai']}", line=dict(color=XANH))
    st.plotly_chart(bo_cuc(fig, 340), width="stretch")
    cach_doc("Giá nằm trên đường MA50 là xu hướng trung hạn tăng; MA20 cắt lên MA50 thường được coi là tín hiệu tích cực.")
    fig = px.line(k.reset_index(), x="ngay", y="rsi", labels={"ngay": "", "rsi": "RSI14"}, color_discrete_sequence=[NAVY])
    fig.add_hline(y=70, line_dash="dash", line_color=DO)
    fig.add_hline(y=30, line_dash="dash", line_color=XANH)
    st.plotly_chart(bo_cuc(fig, 220), width="stretch")
    cach_doc("RSI > 70: quá mua; RSI < 30: quá bán.")
    fig = px.bar(k.reset_index(), x="ngay", y="volume", labels={"ngay": "", "volume": "Khối lượng"}, color_discrete_sequence=[XAM])
    st.plotly_chart(bo_cuc(fig, 200), width="stretch")
    cach_doc("Khối lượng tăng mạnh cùng chiều giá cho thấy xu hướng có lực.")
    for d in cs.dien_giai_ky_thuat(k, p):
        st.markdown(f"- {d}")
    st.caption("Chỉ báo kỹ thuật có nhiều tín hiệu sai; ở đây chỉ là phần phụ cho đầu tư dài hạn.")


def tab_capm(ma: str, ls: pd.DataFrame, ch: dict) -> None:
    capm = kq("capm.csv")
    if ma not in set(capm["ma"]):
        st.info(f"{ma} chưa đủ {ch['capm']['so_thang_toi_thieu']} tháng lợi suất (hoặc bị chặn) nên không hồi quy CAPM.")
        return
    c = capm.set_index("ma").loc[ma]
    c60 = kq("capm_60_thang.csv").set_index("ma")
    k = st.columns(5)
    kpi(k[0], "Beta toàn kỳ", so(c["beta"]), f"60 tháng gần nhất: {so(c60.loc[ma, 'beta']) if ma in c60.index else '–'}")
    kpi(k[1], "Alpha năm hoá", pct(c["alpha_nam"]), f"tháng {pct(c['alpha_thang'], 2)}")
    kpi(k[2], "p-value alpha", f"{so(c['p_alpha'], 3)} / {so(c['p_alpha_bh'], 3)}", "thô / sau BH")
    kpi(k[3], "R²", so(c["r2"]), f"σ riêng năm {pct(c['sigma_rieng_nam'])}")
    kpi(k[4], "Alpha có ý nghĩa?", "CÓ" if c["alpha_co_y_nghia_bh"] else "KHÔNG", "sau hiệu chỉnh Benjamini-Hochberg")
    st.markdown(f"Kiểm phần dư: trung bình {so(c['tb_phan_du'], 5)}; Durbin-Watson {so(c['durbin_watson'])}; "
                f"Jarque-Bera p {so(c['p_jarque_bera'], 3)}; Breusch-Pagan p {so(c['p_breusch_pagan'], 3)}. Sai số chuẩn Newey-West (trễ "
                f"{ch['capm']['newey_west_tre']}). R_m = VN-Index (chỉ số giá, không gồm cổ tức).")
    rf_t = cs.rf_thang(ch["rf"]["nam"])
    d = pd.concat([ls[ma] - rf_t, ls["VNINDEX"] - rf_t], axis=1, keys=["y", "x"]).dropna()
    fig = px.scatter(d, x="x", y="y", labels={"x": "VN-Index − Rf (tháng)", "y": f"{ma} − Rf (tháng)"}, color_discrete_sequence=[NAVY])
    xx = np.linspace(d["x"].min(), d["x"].max(), 20)
    fig.add_scatter(x=xx, y=c["alpha_thang"] + c["beta"] * xx, name="Đường hồi quy", line=dict(color=CAM))
    st.plotly_chart(bo_cuc(fig, 340), width="stretch")
    cach_doc("Độ dốc đường cam là beta; điểm cắt trục tung là alpha tháng. Điểm càng bám sát đường thì R² càng cao.")
    tt = kq_json("tom_tat.json")["capm"]
    fig = px.scatter(capm, x="beta", y="tb_ls_nam", hover_name="ma", opacity=0.35, color_discrete_sequence=[XAM],
                     labels={"beta": "Beta", "tb_ls_nam": "Lợi suất bình quân năm"})
    bb = np.linspace(capm["beta"].quantile(0.01), capm["beta"].quantile(0.99), 20)
    fig.add_scatter(x=bb, y=cs.duong_sml(ch["rf"]["nam"], tt["ls_vnindex_nam"], bb), name="SML", line=dict(color=CAM))
    fig.add_scatter(x=[c["beta"]], y=[c["tb_ls_nam"]], name=ma, mode="markers", marker=dict(size=14, color=DO))
    fig.update_yaxes(range=[capm["tb_ls_nam"].quantile(0.01), capm["tb_ls_nam"].quantile(0.99)])
    st.plotly_chart(bo_cuc(fig, 360), width="stretch")
    cach_doc("SML: E(R) = Rf + β(E(Rm) − Rf). Mã nằm trên đường đã sinh lời hơn mức CAPM yêu cầu cho rủi ro hệ thống của nó.")
    de_hieu(f"Beta {so(c['beta'])}: khi VN-Index tăng/giảm 1%, {ma} trung bình tăng/giảm khoảng {so(c['beta'])}%. Beta là rủi ro hệ "
            f"thống (không đa dạng hoá được); phần σ riêng {pct(c['sigma_rieng_nam'])} giảm được nhờ nắm nhiều mã. "
            "CAPM chỉ có một nhân tố; Fama & French (1993) bổ sung quy mô và giá trị.")
    st.markdown("**Độ nhạy theo Rf ±1 điểm % (toàn bộ mã):**")
    hien_bang(kq("capm_do_nhay_rf.csv"), hide_index=True, width="stretch")


def tab_ho_so_bctc(ma: str, r: pd.Series, ch: dict) -> None:
    csn = kq("chi_so_nam.csv")
    x = csn[csn["ma"] == ma].sort_values("nam")
    if bool(r.get("la_tai_chinh")):
        st.info(ktt.PHUONG_PHAP["ngan hang"])
        return
    if x.empty:
        st.info("Không có BCTC năm cho mã này.")
        return
    hien = x[["nam", "fscore_9", "so_tin_hieu", "diem"] + list(cs.TIN_HIEU)].rename(columns=cs.TIN_HIEU)
    st.markdown("**F-Score Piotroski (2000)** – 1 = đạt, 0 = không đạt, trống = không chấm được (bị loại khỏi mẫu số)")
    hien_bang(hien.tail(8), hide_index=True, width="stretch")
    st.caption("Tín hiệu 'không phát hành thêm cổ phiếu' dùng vốn góp/mệnh giá 10.000 đồng: XẤP XỈ. Năm đầu mỗi mã bị bỏ.")
    p = ch["buffett"]
    st.markdown("**Buffett định lượng** (nguyên tắc: Hagstrom, 2013)")
    cot = ["roe_tb5", "roe_min5", "no_tren_ts", "sigma_roa", "sigma_roa_trung_vi_nam"]
    bf = x[["nam"] + cot + ["so_tieu_chi_dat"]].dropna(subset=["roe_tb5"])
    hien_bang(bf.tail(6).style.format({c: "{:.1%}" for c in cot}), hide_index=True, width="stretch")
    st.caption(f"Ngưỡng: ROE bình quân 5 năm ≥ {p['roe_tb_toi_thieu']:.0%}; không năm nào ROE < {p['roe_nam_toi_thieu']:.0%}; "
               f"nợ/tổng tài sản ≤ {p['no_tren_tai_san_toi_da']:.0%}; σROA ≤ trung vị năm. Chưa đánh giá con hào kinh tế, quản trị.")


def tab_dinh_gia() -> None:
    """Công cụ FCFF/FCFE tương tác với Công ty ABC (MINH HOẠ)."""
    st.warning("**MINH HOẠ – số liệu GIẢ ĐỊNH của 'Công ty ABC', không dùng cho khuyến nghị.**")
    p0 = cau_hinh()["dinh_gia_minh_hoa"]
    c = st.columns(4)
    p = dict(p0)
    nhap = [("ebit", "EBIT (tỷ)"), ("thue", "Thuế suất"), ("khau_hao", "Khấu hao (tỷ)"), ("capex", "CapEx (tỷ)"),
            ("d_von_luu_dong", "ΔVốn lưu động (tỷ)"), ("lai_vay", "Lãi vay (tỷ)"), ("vay_rong", "Vay ròng (tỷ)"), ("no_rong", "Nợ ròng (tỷ)"),
            ("so_cp", "Số cổ phiếu (tỷ cp)"), ("g_dau", "Tăng trưởng giai đoạn đầu"), ("so_nam", "Số năm giai đoạn đầu"),
            ("g_dai", "g dài hạn (Gordon)"), ("wacc", "WACC"), ("rf", "Rf"), ("beta", "Beta"), ("phan_bu_thi_truong", "Phần bù thị trường")]
    for i, (k, nh) in enumerate(nhap):
        p[k] = c[i % 4].number_input(nh, value=float(p0[k]), key=f"abc_{k}", format="%.4f")
    p["so_nam"] = int(p["so_nam"])
    kqd = cs.dinh_gia_abc(p)
    k = st.columns(4)
    kpi(k[0], "FCFF năm 0 (MINH HOẠ)", f"{so(kqd['fcff_0'])} tỷ", "EBIT(1−t) + KH − CapEx − ΔVLĐ")
    kpi(k[1], "Giá/cp từ FCFF (MINH HOẠ)", f"{so(kqd['gia_moi_cp_tu_fcff'], 0)}", f"giá trị cuối kỳ {pct(kqd['ty_trong_cuoi_ky_fcff'])} tổng")
    kpi(k[2], "FCFE năm 0 (MINH HOẠ)", f"{so(kqd['fcfe_0'])} tỷ", "FCFF − lãi vay(1−t) + vay ròng")
    kpi(k[3], "Giá/cp từ FCFE (MINH HOẠ)", f"{so(kqd['gia_moi_cp_tu_fcfe'], 0)}", f"re = Rf + β·phần bù = {pct(kqd['re'])}")
    st.markdown("**Độ nhạy giá/cp (FCFF) theo g dài hạn và WACC – MINH HOẠ**")
    hien_bang(cs.bang_do_nhay_dinh_gia(p).round(0), width="stretch")
    de_hieu("FCFF chiết khấu bằng WACC ra giá trị DOANH NGHIỆP rồi trừ nợ ròng ra vốn chủ; FCFE chiết khấu bằng chi phí vốn chủ (CAPM) ra "
            "thẳng giá trị CỔ PHIẾU. Hai cách khác nhau vì giả định khác nhau; bảng độ nhạy cho thấy kết quả rất nhạy với g và r.")


# ============================================================ TAB 3
def o_chi_so(c: dict) -> None:
    """Một dòng nhập cho một chỉ số trong sổ đăng ký (ô số tự do, không min/max)."""
    k = c["id"]
    cot = st.columns([3, 2, 2, 1.3])
    cot[0].checkbox(f"{c['ten']} ({c['huong'] if c['huong'] != 'khoang' else 'trong khoảng'})", key=f"bat_{k}",
                    help=f"Công thức: {c['cong_thuc']}. Lý thuyết: {c['ly_thuyet']}")
    tat = not st.session_state[f"bat_{k}"]
    if c["huong"] == "khoang":
        cot[1].number_input(f"Từ ({c['don_vi']})", key=f"gt_{k}", disabled=tat, format="%.4g")
        cot[2].number_input(f"Đến ({c['don_vi']})", key=f"gt2_{k}", disabled=tat, format="%.4g")
    else:
        cot[1].number_input(f"Ngưỡng ({c['don_vi']})", key=f"gt_{k}", disabled=tat, format="%.4g")
        cot[2].caption(c["cong_thuc"][:90])
    cot[3].number_input("Trọng số", key=f"ts_{k}", disabled=tat, format="%.3g")


def dat_lai_mac_dinh() -> None:
    dat_widget_theo_cfg(loc.cau_hinh_mac_dinh(cau_hinh()))


def nap_cau_hinh() -> None:
    f = st.session_state.get("tep_cfg")
    if f is not None:
        try:
            dat_widget_theo_cfg(loc.tu_json(f.getvalue().decode("utf-8"), cau_hinh()))
            st.session_state["thong_bao_nap"] = "Đã nạp cấu hình."
        except (ValueError, KeyError) as e:
            st.session_state["thong_bao_nap"] = f"Tệp cấu hình không hợp lệ: {e}"


def tab_bo_loc() -> None:
    dau_tab(3)
    st.header("Bộ lọc cổ phiếu")
    ch = cau_hinh()
    de_hieu("Mọi ngưỡng là ô nhập số tự do: gõ giá trị bất kỳ, ứng dụng không tự cắt, chỉ cảnh báo khi giá trị phi lý. "
            "Bật/tắt từng chỉ số; trọng số dùng cho điểm xếp hạng.")
    with st.container(border=True):
        st.markdown("**Điều kiện phân tích (nhóm cổ phiếu đủ điều kiện)**")
        c = st.columns([1, 1, 1, 2, 2])
        for i, san in enumerate(["HOSE", "HNX", "UPCOM"]):
            c[i].checkbox(san, key=f"san_{san}")
        c[3].number_input("GTGD bình quân 60 phiên tối thiểu (tỷ đồng)", key="dk_gtgd", format="%.4g")
        c[4].number_input("Số tháng lợi suất tối thiểu", key="dk_thang", step=1)
    with st.container(border=True):
        st.markdown("**Sổ đăng ký chỉ số sàng lọc**")
        for cc in loc.so_dang_ky(ch):
            o_chi_so(cc)
    c = st.columns([1.3, 1.6, 1.6, 2.5])
    c[0].number_input("Số mã N", key="so_ma", step=1)
    c[1].button("↺ Đặt lại mặc định", on_click=dat_lai_mac_dinh, width="stretch")
    cfg = cfg_hien_tai()
    c[2].download_button("⬇️ Tải cấu hình (JSON)", loc.sang_json(cfg).encode("utf-8"), file_name="cau_hinh_loc.json", width="stretch")
    with c[3]:
        st.file_uploader("Nạp cấu hình (JSON)", type=["json"], key="tep_cfg", label_visibility="collapsed")
        st.button("Nạp cấu hình", on_click=nap_cau_hinh)
    if st.session_state.get("thong_bao_nap"):
        st.caption(st.session_state.pop("thong_bao_nap"))
    so_thu = loc.bo_dem_cau_hinh(st.session_state["da_thu"], cfg)
    st.markdown(f"Mã băm cấu hình: `{loc.ma_bam_cau_hinh(cfg)}` · Số cấu hình đã thử trong phiên: **{so_thu}**")
    if so_thu > 1:
        st.warning(f"Bạn đã thử {so_thu} cấu hình. Chọn cấu hình đẹp nhất trên cùng dữ liệu là ĐÀO BỚI DỮ LIỆU: kết quả kiểm thử của nó "
                   "không còn là ngoài mẫu thật.")
    for cb in loc.canh_bao_gia_tri(ch, cfg):
        st.warning(cb)
    p = pdm_hien_tai()
    rb = dm.kiem_rang_buoc(cfg["so_ma"], p["san"], p["tran"])
    if rb:
        st.error(rb)
    kqloc = chay_loc(json.dumps(cfg, sort_keys=True))
    b = kqloc["bang"]
    du = b[b["du_dieu_kien"]]
    dat = b[b["dat_tat_ca"]]
    k = st.columns(4)
    kpi(k[0], "Danh sách ban đầu", so(len(b), 0), f"tháng {thang_hien_tai()}")
    kpi(k[1], "Đủ điều kiện phân tích", so(len(du), 0), " · ".join(f"{s_} {n}" for s_, n in du.groupby("san")["ma"].count().items()))
    kpi(k[2], "Đạt mọi chỉ số đang bật", so(len(dat), 0), "")
    kpi(k[3], "N mã đứng đầu", ", ".join(kqloc["top"]["ma"]) or "không có", "")
    if len(dat) == 0:
        st.warning("Không mã nào đạt: hãy nới ngưỡng hoặc tắt bớt chỉ số.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Các tầng đủ điều kiện**")
        hien_bang(kqloc["tang"], hide_index=True, width="stretch", column_config={"tang": st.column_config.TextColumn("Tầng", width="medium"),
                                                                                 "so_ma": st.column_config.NumberColumn("Số mã", width="small", format="localized")})
    with c2:
        ph = kqloc["pheu"]
        fig = go.Figure(go.Funnel(y=ph["buoc"].str.slice(0, 48), x=ph["so_ma_con_lai"], marker_color=CAM, textinfo="value"))
        st.plotly_chart(bo_cuc(fig, 340), width="stretch")
        cach_doc("Số mã còn lại sau khi áp lần lượt từng chỉ số đang bật.")
    st.subheader("Mã đạt bộ lọc và điểm xếp hạng")
    c = st.columns(3)
    tim = c[0].text_input("Tìm mã/tên", key="tim_loc")
    san_l = c[1].multiselect("Sàn", sorted(dat["san"].dropna().unique()), key="loc_san")
    ng_l = c[2].multiselect("Ngành", sorted(dat["nganh_cap1"].dropna().unique()), key="loc_nganh")
    x = dat.sort_values("diem_xep_hang", ascending=False)
    if tim:
        x = x[x["ma"].str.contains(tim.upper()) | x["ten"].fillna("").str.lower().str.contains(tim.lower())]
    if san_l:
        x = x[x["san"].isin(san_l)]
    if ng_l:
        x = x[x["nganh_cap1"].isin(ng_l)]
    cot = list(dict.fromkeys(["ma", "ten", "san", "nganh_cap1", "diem_xep_hang"]
                             + [cc["cot"] for cc in loc.so_dang_ky(ch) if cfg["chi_so"][cc["id"]]["bat"]]))
    hien_bang(x[cot], hide_index=True, width="stretch")
    tai_bang(x[cot], "ma_dat_bo_loc", "dat", excel=True)
    st.subheader("Phân phối chỉ số và ngưỡng")
    sk = {cc["ten"]: cc for cc in loc.so_dang_ky(ch)}
    ten_c = st.selectbox("Chỉ số", list(sk), key="phan_phoi_cs")
    cc = sk[ten_c]
    v = du[cc["cot"]].dropna() / cc["he_so"]
    fig = px.histogram(v, nbins=60, labels={"value": f"{ten_c} ({cc['don_vi']})"}, color_discrete_sequence=[NAVY])
    g = cfg["chi_so"][cc["id"]]["gia_tri"]
    for gg in (g if isinstance(g, list) else [g]):
        fig.add_vline(x=gg, line_color=DO, line_dash="dash")
    fig.update_layout(showlegend=False)
    st.plotly_chart(bo_cuc(fig, 300), width="stretch")
    cach_doc("Cột là số mã đủ điều kiện theo giá trị chỉ số; vạch đỏ là ngưỡng đang nhập.")
    fig = px.scatter(du.assign(ket_qua=np.where(du["dat_tat_ca"], "Đạt", "Loại")), x="sigma_nam_36", y="tb_nam_36", color="ket_qua",
                     hover_name="ma", color_discrete_map={"Đạt": XANH, "Loại": XAM},
                     labels={"sigma_nam_36": "Độ lệch chuẩn năm (36 tháng)", "tb_nam_36": "Lợi suất bình quân năm (36 tháng)", "ket_qua": ""})
    st.plotly_chart(bo_cuc(fig, 380), width="stretch")
    cach_doc("Mỗi điểm là một mã đủ điều kiện; màu xanh là mã đạt bộ lọc. Góc trên trái = lợi suất cao, rủi ro thấp.")
    kiem_chung_diem()


def kiem_chung_diem() -> None:
    """Mục 5.7: kiểm chứng F-Score và Buffett bằng lợi suất năm sau."""
    st.subheader("Kiểm chứng điểm bằng lợi suất năm sau")
    tt = kq_json("tom_tat.json")
    f, b = tt.get("kiem_chung_fscore", {}), tt.get("kiem_chung_buffett", {})
    if not f:
        return
    k = st.columns(4)
    kpi(k[0], "Quan sát F-Score", so(f["so_qs"], 0), f"BCTC {f['nam'][0]}–{f['nam'][1]}, mua tháng 5 năm sau")
    kpi(k[1], "Spearman điểm – lợi suất", so(f["spearman"], 3), f"p = {so(f['p_spearman'], 2)}")
    kpi(k[2], "Nhóm cao − thấp", pct(f["chenh_cao_thap"]), f"p Welch = {so(f['p_welch'], 2)}; cao > thấp {f['so_nam_cao_hon_thap']}/{f['so_nam']} năm")
    kpi(k[3], "Đạt Buffett − không đạt", pct(b.get("chenh_dat_khong_dat")), f"p = {so(b.get('p_welch'), 2)}; {b.get('so_nam_dat_hon')}/{b.get('so_nam')} năm")
    nh = kq("kiem_chung_fscore_nhom.csv")
    if len(nh):
        nh = nh.assign(nhom=nh["nhom"].replace({"1_thap": "Thấp", "2_giua": "Giữa", "3_cao": "Cao"}))
        fig = px.bar(nh[nh["nam"].astype(str) != "Gộp"], x="nam", y="ls_tb", color="nhom", barmode="group",
                     labels={"ls_tb": "Lợi suất bình quân năm sau", "nam": "Năm BCTC", "nhom": "Nhóm F-Score"},
                     color_discrete_sequence=[DO, VANG, XANH])
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Nếu F-Score có tác dụng, cột xanh (điểm cao) phải cao hơn cột đỏ (điểm thấp) ở hầu hết các năm.")
    phan_tach = f["p_welch"] < 0.05 and f["chenh_cao_thap"] > 0
    st.markdown(f"**Kết luận:** F-Score {'PHÂN TÁCH có ý nghĩa thống kê' if phan_tach else 'KHÔNG phân tách nhất quán'} lợi suất năm sau "
                "trên nhóm cổ phiếu đủ điều kiện (Piotroski, 2000 tìm thấy phân tách ở Mỹ; kết quả ở Việt Nam được trình bày nguyên trạng).")
    with st.expander("Bảng chi tiết theo năm"):
        hien_bang(kq("kiem_chung_fscore.csv"), hide_index=True, width="stretch")
        hien_bang(kq("kiem_chung_buffett.csv"), hide_index=True, width="stretch")


# ============================================================ TAB 4
def tab_danh_muc() -> None:
    dau_tab(4)
    st.header("Danh mục tối ưu")
    ch = cau_hinh()
    cfg = cfg_hien_tai()
    top = chay_loc(json.dumps(cfg, sort_keys=True))["top"]["ma"].tolist()
    ls = loi_suat()
    co_ls = [m for m in ls.columns if m not in ("VNINDEX", "HNXINDEX")]
    with st.container(border=True):
        c = st.columns(4)
        c[0].radio("Mục tiêu", dm.PHUONG_AN, key="dm_muc_tieu")
        c[1].selectbox("Lợi suất kỳ vọng μ", ["thu_hep", "mau", "capm"], key="dm_che_do_mu",
                       format_func=lambda x: {"thu_hep": "Thu hẹp (mặc định)", "mau": "Trung bình mẫu", "capm": "CAPM ngụ ý"}[x])
        c[1].number_input("λ thu hẹp", key="dm_lambda_thu_hep", format="%.3g")
        c[2].selectbox("Hiệp phương sai Σ", ["ledoit_wolf", "mau"], key="dm_che_do_sigma",
                       format_func=lambda x: {"ledoit_wolf": "Ledoit-Wolf (mặc định)", "mau": "Mẫu"}[x])
        c[2].number_input("Vốn đầu tư (tỷ đồng)", key="dm_von_dau_tu", format="%.4g")
        c[3].number_input("Sàn tỷ trọng (0–1)", key="dm_san", format="%.4g")
        c[3].number_input("Trần tỷ trọng (0–1)", key="dm_tran", format="%.4g")
        c[3].number_input("Trần theo ngành (0 = không dùng)", key="dm_tran_nganh", format="%.4g")
    nguon = st.radio("Danh sách mã", ["N mã đứng đầu bộ lọc (tab 3)", "Tự chọn"], horizontal=True, key="dm_nguon")
    if nguon == "Tự chọn":
        cac_ma = st.multiselect("Chọn mã", co_ls, default=[m for m in top if m in co_ls], key="dm_tu_chon")
    else:
        cac_ma = [m for m in top if m in co_ls]
        st.markdown("Mã: " + (", ".join(cac_ma) or "không có (bộ lọc rỗng)"))
    p = pdm_hien_tai()
    rb = dm.kiem_rang_buoc(len(cac_ma), p["san"], p["tran"])
    if rb or len(cac_ma) < 2:
        st.error(rb or "Cần ít nhất 2 mã để tối ưu.")
        return
    try:
        kqd = chay_danh_muc(tuple(cac_ma), json.dumps(p, sort_keys=True))
    except (ValueError, np.linalg.LinAlgError) as e:
        st.error(f"Không ước lượng được: {e}")
        return
    rf = ch["rf"]["nam"]
    w = kqd["ty_trong"][p["muc_tieu"]]
    hs = kqd["hieu_suat"]
    st.caption(f"Cửa sổ ước lượng {kqd['thang_uoc_luong'][0]} → {kqd['thang_uoc_luong'][1]} ({kqd['so_thang_uoc_luong']} tháng); "
               f"bộ tối ưu {'đã hội tụ' if all(x['hoi_tu'] for x in kqd['hoi_tu'].values()) else 'CHƯA hội tụ, nên đổi ràng buộc'}. Lợi suất/rủi ro dưới đây là ƯỚC LƯỢNG từ quá khứ.")
    k = st.columns(5)
    h = hs.loc[p["muc_tieu"]]
    kpi(k[0], "Lợi suất kỳ vọng năm", pct(h["loi_suat"]), p["muc_tieu"])
    kpi(k[1], "Độ lệch chuẩn năm", pct(h["do_lech"]), "")
    kpi(k[2], "Sharpe kỳ vọng", so(h["sharpe"]), f"Rf {pct(rf, 2)} GIẢ ĐỊNH")
    kpi(k[3], "Số mã hiệu dụng 1/Σw²", so(h["so_ma_hieu_dung"], 1), f"trên {len(w)} mã")
    kpi(k[4], "Tỷ số đa dạng hoá", so(h["ty_so_da_dang_hoa"]), "Σw·σ / σ_p")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.markdown("**Tỷ trọng ba cách**")
        hien_bang(kqd["ty_trong"].style.format("{:.1%}"), width="stretch")
        hien_bang(hs.style.format({"loi_suat": "{:.1%}", "do_lech": "{:.1%}", "sharpe": "{:.2f}", "so_ma_hieu_dung": "{:.1f}",
                                      "ty_so_da_dang_hoa": "{:.2f}"}), width="stretch")
    with c2:
        gmv = pd.Series(dm.gmv_giai_tich(kqd["cov"]), index=w.index)
        tg = pd.Series(dm.tiep_tuyen_giai_tich(kqd["mu"], kqd["cov"], rf), index=w.index)
        st.markdown("**So với nghiệm giải tích KHÔNG ràng buộc**")
        hien_bang(pd.DataFrame({"GMV giải tích": gmv, "Tiếp tuyến giải tích": tg}).style.format("{:.1%}"), width="stretch")
        st.caption("Nghiệm giải tích cho phép bán khống và không có sàn/trần nên có thể âm hoặc rất lớn: đó là lý do cần ràng buộc.")
    canh_bao_tung_ma(w, p, ch)
    gt = dm.giai_thich(w, kqd, rf, p["san"], p["tran"])
    st.subheader("Vì sao có các tỷ trọng này")
    lon = gt["ty_trong"].idxmax()
    r = gt.loc[lon]
    cham = gt[gt["rang_buoc_cham"] != ""]
    st.markdown(f"- **{lon}** được nhiều nhất ({pct(r['ty_trong'])}): lợi suất kỳ vọng {pct(r['mu_nam'])} (trung vị danh mục "
                f"{pct(gt['mu_nam'].median())}), tương quan với phần còn lại {so(r['tuong_quan_phan_con_lai'])}, đóng góp rủi ro "
                f"{pct(r['dong_gop_rui_ro'])}.\n- Ràng buộc đang CHẠM: "
                + (", ".join(f"{m} chạm {v}" for m, v in cham["rang_buoc_cham"].items()) or "không có") +
                ".\n- Sharpe cận biên ≈ 0 ở nghiệm tối ưu nếu không chạm ràng buộc; dương = muốn thêm nhưng bị trần chặn (Markowitz, 1952).")
    hien_bang(gt.style.format({"ty_trong": "{:.1%}", "mu_nam": "{:.1%}", "sigma_nam": "{:.1%}", "beta": "{:.2f}", "dong_gop_rui_ro": "{:.1%}",
                                  "sharpe_can_bien": "{:+.3f}", "tuong_quan_phan_con_lai": "{:.2f}"}), width="stretch")
    c1, c2 = st.columns(2)
    with c1:
        d = pd.DataFrame({"Tỷ trọng": gt["ty_trong"], "Đóng góp rủi ro": gt["dong_gop_rui_ro"]}).reset_index(names="ma")
        fig = px.bar(d.melt(id_vars="ma"), x="ma", y="value", color="variable", barmode="group", labels={"value": "", "ma": "", "variable": ""},
                     color_discrete_sequence=[NAVY, CAM])
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(bo_cuc(fig, 340), width="stretch")
        cach_doc("Đóng góp rủi ro = w_i(Σw)_i/σ_p², tổng 100%. Mã có cột cam cao hơn cột xanh gánh nhiều rủi ro hơn phần vốn của nó.")
    with c2:
        fig = px.imshow(kqd["x"].corr(), text_auto=".2f", color_continuous_scale=[[0, "#2E86AB"], [0.5, "white"], [1, DO]], zmin=-1, zmax=1)
        st.plotly_chart(bo_cuc(fig, 340), width="stretch")
        cach_doc("Tương quan thấp (màu nhạt/xanh) giữa các mã giúp đa dạng hoá làm giảm rủi ro danh mục.")
    bien = dm.duong_bien(kqd["mu"], kqd["cov"], p)
    sd = np.sqrt(np.diag(kqd["cov"].values))
    fig = go.Figure()
    fig.add_scatter(x=bien["do_lech"], y=bien["loi_suat"], name="Đường biên hiệu quả (có ràng buộc)", line=dict(color=NAVY, width=3))
    xx = np.linspace(0, max(sd.max(), bien["do_lech"].max()) * 1.05, 20)
    fig.add_scatter(x=xx, y=rf + hs.loc["Sharpe cao nhất", "sharpe"] * xx, name="CML", line=dict(color=CAM, dash="dash"))
    fig.add_scatter(x=sd, y=kqd["mu"].values, text=list(kqd["mu"].index), mode="markers+text", textposition="top center", name="Từng mã",
                    marker=dict(color=XAM, size=9))
    for i, pa in enumerate(dm.PHUONG_AN):
        fig.add_scatter(x=[hs.loc[pa, "do_lech"]], y=[hs.loc[pa, "loi_suat"]], mode="markers", name=pa,
                        marker=dict(size=15, symbol="star", color=[VANG, XANH, DO][i]))
    fig.update_xaxes(title="Độ lệch chuẩn năm", tickformat=".0%")
    fig.update_yaxes(title="Lợi suất kỳ vọng năm", tickformat=".0%")
    st.plotly_chart(bo_cuc(fig, 440), width="stretch")
    cach_doc("Đường xanh đậm: rủi ro nhỏ nhất cho mỗi mức lợi suất. CML đi từ Rf qua danh mục Sharpe cao nhất (tiếp điểm).")
    se = dm.sai_so_chuan_mu(kqd["x"])
    st.markdown(f"**Sai số ước lượng μ:** sai số chuẩn năm hoá / μ mẫu (trung vị) = **{so(se['ty_le_se_tren_mu'].median())}** → lợi suất kỳ vọng "
                "rất nhiễu, vì vậy mặc định thu hẹp μ (Michaud, 1989).")
    st.subheader("Độ ổn định tỷ trọng (bootstrap)")
    khoa_boot = (tuple(cac_ma), json.dumps(p, sort_keys=True))
    if st.button(f"Chạy bootstrap {p['so_lan_bootstrap']} lần", key="nut_boot"):
        with st.spinner("Đang lấy mẫu lại và tối ưu lại…"):
            st.session_state["boot"] = (khoa_boot, dm.bootstrap_ty_trong(kqd["x"], ls["VNINDEX"], rf, p, p["muc_tieu"]))
    bt = st.session_state.get("boot")
    if bt and bt[0] == khoa_boot:
        fig = px.box(bt[1].melt(var_name="ma", value_name="ty_trong"), x="ma", y="ty_trong", color_discrete_sequence=[NAVY])
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Hộp càng dài thì tỷ trọng mã đó càng nhạy với dữ liệu: đừng tin tuyệt đối vào con số tỷ trọng.")
        dl = bt[1].std()
        if (dl > 0.10).any():
            st.warning("Tỷ trọng dao động lớn (độ lệch chuẩn > 10 điểm %): " + ", ".join(f"{m} ±{pct(v, 0)}" for m, v in dl[dl > 0.10].items()))
    st.subheader("Lệnh mua theo lô 100")
    gc = gia_cuoi(tuple(cac_ma))
    lenh, tien = dm.quy_doi_lo(w, gc["close"].reindex(w.index), p["von_dau_tu"], p["lo"])
    lenh = lenh.reset_index(names="ma")
    lenh["ngay_gia"] = gc["ngay"].reindex(lenh["ma"]).dt.strftime("%d/%m/%Y").values
    nay = dac_trung_theo_thang()[thang_hien_tai()].set_index("ma")
    lenh["gtgd_60_ty"] = (nay["gtgd_60"].reindex(lenh["ma"]) / 1e9).values
    lenh["so_phien_can_mua"] = np.ceil(lenh["gia_tri"] / (lenh["gtgd_60_ty"] * 1e9 * p["ty_le_khop_moi_phien"]))
    hien_bang(lenh.style.format({"gtgd_60_ty": "{:.2f}", "so_phien_can_mua": "{:.0f}", "ty_trong_muc_tieu": "{:.1%}", "gia": "{:,.0f}", "so_cp": "{:,.0f}", "gia_tri": "{:,.0f}",
                                    "ty_trong_thuc": "{:.1%}"}), hide_index=True, width="stretch")
    st.markdown(f"Tiền mặt còn lại: **{so(tien, 0)} đồng** (chưa tính phí). Giá đóng cửa thật phiên gần nhất. "
                f"Số phiên cần mua là GIẢ ĐỊNH mỗi phiên chỉ khớp tối đa {pct(p['ty_le_khop_moi_phien'], 0)} giá trị giao dịch bình quân 60 phiên.")
    tai_bang(lenh.assign(tien_mat_con_lai=tien), "lenh_mua_lo100", "lenh", excel=True)
    st.caption(kn.CANH_BAO)
    so_sanh_hai_cau_hinh(cfg, p, cac_ma, kqd)


def canh_bao_tung_ma(w: pd.Series, p: dict, ch: dict) -> None:
    """Cảnh báo dữ liệu và rủi ro của từng mã trong danh mục đang xem."""
    nay = dac_trung_theo_thang()[thang_hien_tai()].set_index("ma")
    cb = dm.canh_bao_danh_muc(w, nay["gtgd_60"], doc_gia(cac_ma=list(w.index)), nay["nam_bctc"], p, p["canh_bao"],
                              st.session_state["dk_gtgd"] * 1e9)
    st.subheader("Cảnh báo từng mã trong danh mục")
    if len(cb):
        for r in cb.itertuples():
            st.warning(f"**{r.ma} · {r.loai}:** {r.noi_dung}.")
    else:
        st.success("Không mã nào chạm các mức cảnh báo về tỷ trọng, thanh khoản hay giá giảm sâu.")


def so_sanh_hai_cau_hinh(cfg: dict, p: dict, cac_ma: list, kqd: dict) -> None:
    st.subheader("So sánh hai cấu hình")
    hien = {"ma_bam": loc.ma_bam_cau_hinh({"loc": cfg, "dm": p, "ma": cac_ma}), "ty_trong": kqd["ty_trong"][p["muc_tieu"]],
            "hs": kqd["hieu_suat"].loc[p["muc_tieu"]], "muc_tieu": p["muc_tieu"]}
    if st.button("Ghi nhớ cấu hình hiện tại làm A", key="ghi_A"):
        st.session_state["cau_hinh_A"] = hien
    a = st.session_state.get("cau_hinh_A")
    if not a:
        st.caption("Bấm nút để ghi nhớ cấu hình này, đổi tham số ở tab 3 hoặc phía trên, rồi quay lại so sánh A với B (hiện tại).")
        return
    c1, c2 = st.columns(2)
    for col, ten, x in [(c1, "A (đã ghi nhớ)", a), (c2, "B (hiện tại)", hien)]:
        with col:
            st.markdown(f"**{ten}** · `{x['ma_bam']}` · {x['muc_tieu']}")
            st.markdown(f"Lợi suất {pct(x['hs']['loi_suat'])} · σ {pct(x['hs']['do_lech'])} · Sharpe {so(x['hs']['sharpe'])}")
            hien_bang(x["ty_trong"].rename("ty_trong").to_frame().style.format("{:.1%}"), width="stretch")


# ============================================================ TAB 5
@st.cache_data(show_spinner=False, max_entries=10)
def kiem_thu_cau_hinh(cfg_json: str, p_json: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward cho cấu hình đang chọn (cache theo mã băm)."""
    ch = cau_hinh()
    cfg, p = json.loads(cfg_json), json.loads(p_json)
    cfg["dieu_kien"]["so_thang_toi_thieu"] = ch["kiem_thu"]["so_thang_toi_thieu"]
    ls, m = loi_suat(), kq("cong_tac_m_lich_su.csv")
    return kt.mo_phong(dac_trung_theo_thang(), ls, ls["VNINDEX"], ch, cfg, p, p["muc_tieu"], ch["kiem_thu"]["phi"], thang_bi_chan(),
                       pd.Period(ch["kiem_thu"]["thang_bat_dau"], "M"), ls.index.max(), ls_giu=doc_loi_suat_thang("loi_suat_nam_giu.parquet"),
                       m_bat=pd.Series(m["bat"].astype(bool).values, index=pd.PeriodIndex(m["thang"], freq="M")), che_do_m=ch["kiem_thu"]["che_do_m"])


def muc_phu_thuoc(hq: pd.DataFrame) -> None:
    """Kết quả phụ thuộc vào tháng chọn mã, số mã và một vài năm: nêu thẳng ngay dưới con số chính."""
    dn, nam, gd = kq("do_nhay_nguong.csv"), kq("kiem_thu_dong_gop_nam.csv"), kq("kiem_thu_theo_giai_doan.csv")
    if dn.empty or nam.empty:
        return
    st.subheader("Phần vượt VN-Index đến từ đâu")
    goc, vni = dn.iloc[0]["cagr_moi"], gd[(gd["giai_doan"] == "Dữ liệu mới") & (gd["chien_luoc"] == "VN-Index")]["cagr"].iloc[0]
    th = dn[dn["nhom"] == "Tháng chọn lại mã"]
    kem = int((th["cagr_moi"] <= vni).sum())
    n5 = dn[dn["bien_the"] == "N = 5"]["cagr_moi"].iloc[0]
    lon = nam.sort_values("chenh", ascending=False).head(3)
    st.warning(f"Con số {pct(goc)}/năm ứng với việc chọn mã vào **tháng 5**, mức cao nhất trong 12 tháng đã thử. Chuyển sang tháng khác, kết quả từ "
               f"{pct(th['cagr_moi'].min())} đến {pct(th['cagr_moi'].max())}/năm và {kem}/11 tháng không hơn VN-Index ({pct(vni)}). Với N = 5 mã, kết quả là {pct(n5)}. "
               f"Phần vượt tập trung ở các năm {', '.join(str(int(x)) for x in sorted(lon['nam']))}: bỏ riêng năm {int(lon.iloc[0]['nam'])} thì chênh lệch còn "
               f"{pct(lon.iloc[0]['chenh_cagr_neu_bo_nam'])}/năm.")
    c1, c2 = st.columns(2)
    x = pd.concat([th, dn.iloc[[0]].assign(bien_the="Tháng 5")])
    x = x.assign(thang=x["bien_the"].str.extract(r"(\d+)")[0].astype(int)).sort_values("thang")
    with c1:
        fig = px.bar(x, x="thang", y="cagr_moi", text_auto=".1%", labels={"thang": "Tháng chọn lại mã", "cagr_moi": "CAGR dữ liệu mới"}, color_discrete_sequence=[NAVY])
        fig.add_hline(y=vni, line_dash="dash", line_color=DO, annotation_text=f"VN-Index {pct(vni)}")
        fig.update_xaxes(dtick=1)
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Cùng một bộ lọc, chỉ khác tháng chọn lại mã. Cột thấp hơn vạch đỏ là kém VN-Index.")
    with c2:
        fig = px.bar(nam, x="nam", y="chenh", text_auto=".1%", labels={"nam": "Năm", "chenh": "Danh mục trừ VN-Index"}, color_discrete_sequence=[CAM])
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Chênh lệch lợi suất từng năm so với VN-Index; năm 2026 tính tới hết tháng 11.")
    st.markdown("**Kết quả theo từng giai đoạn**")
    hien_bang(gd[["giai_doan", "tu", "den", "chien_luoc", "cagr", "sharpe", "sut_giam_lon_nhat", "t_nw_vuot_troi"]].style.format(
        {"cagr": "{:.1%}", "sharpe": "{:.2f}", "sut_giam_lon_nhat": "{:.1%}", "t_nw_vuot_troi": "{:.2f}"}, na_rep="–"), hide_index=True, width="stretch")
    with st.expander("Bảng độ nhạy đầy đủ: đổi một tham số mỗi lần, có và không có công tắc M"):
        cot = {c: "{:.1%}" for c in dn if c.startswith(("cagr", "sut_giam"))} | {c: "{:.2f}" for c in dn if c.startswith(("t_", "sharpe"))} | {"so_ma_tb": "{:.1f}"}
        hien_bang(dn.style.format(cot), hide_index=True, width="stretch")
        tai_bang(dn, "do_nhay_nguong", "dn")
        st.caption("Chỉ để công bố; tham số mặc định không đổi theo bảng này.")


def tab_kiem_thu() -> None:
    dau_tab(5)
    st.header("Kiểm thử: dữ liệu quá khứ → dữ liệu mới")
    ch, tt = cau_hinh(), kq_json("tom_tat.json")
    lsm = kq("kiem_thu_loi_suat_thang.csv").copy()
    if lsm.empty:
        st.info("Chưa có kết quả kiểm thử: chạy chay_pipeline.py.")
        return
    lsm.index = pd.PeriodIndex(lsm.pop("thang"), freq="M")
    r_tt = loi_suat()["VNINDEX"]
    rf_t = cs.rf_thang(ch["rf"]["nam"])
    k = tt["kiem_thu"]
    moc = st.date_input("Mốc cắt học / dữ liệu mới (nhập tự do)", value=pd.Timestamp(ch["giai_doan"]["moc_cat"]), key="moc_cat")
    moc_p = pd.Period(pd.Timestamp(moc), "M")
    chuoi = {c: lsm[c].dropna() for c in lsm.columns}
    if st.checkbox("Thêm kết quả walk-forward cho cấu hình đang chọn ở tab 3–4 (tính trên web, có thể mất vài chục giây)", key="kt_cfg"):
        cfg, p = cfg_hien_tai(), pdm_hien_tai()
        with st.spinner("Đang chạy walk-forward…"):
            r_cfg, nk_cfg = kiem_thu_cau_hinh(json.dumps(cfg, sort_keys=True), json.dumps(p, sort_keys=True))
        chuoi[f"Cấu hình đang chọn ({loc.ma_bam_cau_hinh(cfg)})"] = r_cfg["ls_rong"]
        with st.expander("Nhật ký tái cân bằng của cấu hình đang chọn"):
            hien_bang(nk_cfg, hide_index=True, width="stretch")
    hq = kt.theo_pha(chuoi, moc_p, rf_t, r_tt, {})
    st.caption(f"Tái cân bằng tháng {ch['kiem_thu']['thang_tai_can_bang']} hằng năm, từ {k['thang_dau']} tới {k['thang_cuoi']} (dữ liệu tới tháng "
               f"{k['thang_cuoi']}); phí {pct(ch['kiem_thu']['phi'])} trên phần danh mục thay đổi, kể cả khi mua bán vì công tắc M; mốc cắt {moc_p}. "
               f"Chạy ngày {k.get('ngay_chay', '–')}, mã băm tham số {k.get('ma_bam_tham_so', '–')}. Đây là số MÔ PHỎNG trên dữ liệu quá khứ, không phải giao dịch thật.")
    h = hq.set_index(["pha", "chien_luoc"])
    pha_moi = "Dữ liệu mới (> mốc cắt)"
    c = st.columns(4)
    for i, pha in enumerate(["Học (≤ mốc cắt)", pha_moi, "Toàn kỳ"]):
        a, v = h.loc[(pha, "Cấu hình hiện tại"), "cagr"], h.loc[(pha, "VN-Index"), "cagr"]
        kpi(c[i], f"Lợi suất/năm, {pha}", pct(a), f"VN-Index {pct(v)} (MÔ PHỎNG)")
    sg = kq("kiem_thu_suy_giam.csv")
    kpi(c[3], "Suy giảm ngoài mẫu bình quân", so(sg[sg["chien_luoc"] == "Cấu hình hiện tại"]["suy_giam"].mean()), "Sharpe kỳ vọng − thực hiện")
    a, v = h.loc[(pha_moi, "Cấu hình hiện tại"), "cagr"], h.loc[(pha_moi, "VN-Index"), "cagr"]
    if a < v:
        st.error(f"Nói thẳng: trên dữ liệu mới, cấu hình mặc định THUA VN-Index ({pct(a)} so với {pct(v)}/năm).")
    else:
        st.success(f"Trên dữ liệu mới, cấu hình mặc định đạt {pct(a)}/năm so với VN-Index {pct(v)}/năm. p Newey-West của lợi suất vượt trội "
                   f"tháng = {so(h.loc[(pha_moi, 'Cấu hình hiện tại'), 'p_nw_vuot_troi'], 2)} (p ≥ 0,05 nghĩa là chưa đủ bằng chứng thống kê).")
    muc_phu_thuoc(hq)
    st.subheader("Bảng so sánh các chiến lược")
    pha = st.radio("Pha", ["Học (≤ mốc cắt)", pha_moi, "Toàn kỳ"], index=1, horizontal=True, key="pha_kt")
    dinh_dang = ({c_: "{:.1%}" for c_ in ["cagr", "do_lech_nam", "sut_giam_lon_nhat", "tong_loi_suat", "alpha_nam", "vuot_troi_tb_thang"]}
                 | {c_: "{:.2f}" for c_ in ["sharpe", "beta", "t_nw_vuot_troi"]} | {c_: "{:.3f}" for c_ in ["p_alpha", "p_nw_vuot_troi"]})
    bang = hq[hq["pha"] == pha].drop(columns="pha")
    hien_bang(bang.style.format({k_: v_ for k_, v_ in dinh_dang.items() if k_ in bang}, na_rep="–"), hide_index=True, width="stretch")
    tai_bang(hq, "kiem_thu_hieu_qua", "hq", excel=True)
    mac = [x for x in ["Cấu hình hiện tại", "Lọc + Chia đều", "Chia đều toàn bộ nhóm đủ điều kiện", "VN-Index"] if x in chuoi]
    chon = st.multiselect("Chiến lược trên biểu đồ", list(chuoi), default=mac + [x for x in chuoi if x.startswith("Cấu hình đang")], key="kt_chon")
    fig = go.Figure()
    for i, ten in enumerate(chon):
        r = chuoi[ten]
        fig.add_scatter(x=r.index.to_timestamp(), y=np.log((1 + r).cumprod()), name=ten, line=dict(color=MAU[i % len(MAU)]))
    fig.add_vrect(x0=lsm.index.min().to_timestamp(), x1=moc_p.to_timestamp(how="end"), fillcolor="#DDE3F0", opacity=0.45, line_width=0,
                  annotation_text="Pha học", annotation_position="top left")
    fig.update_yaxes(title="log giá trị tích luỹ")
    fig.update_xaxes(range=[lsm.index.min().to_timestamp(), lsm.index.max().to_timestamp(how="end")])
    st.plotly_chart(bo_cuc(fig, 420), width="stretch")
    cach_doc("Trục tung log: độ dốc là tốc độ tăng trưởng. Vùng xanh nhạt là pha học (≤ mốc cắt), phần còn lại là dữ liệu mới.")
    fig = go.Figure()
    for i, ten in enumerate(chon):
        g = (1 + chuoi[ten]).cumprod()
        fig.add_scatter(x=g.index.to_timestamp(), y=g / g.cummax() - 1, name=ten, line=dict(color=MAU[i % len(MAU)]))
    fig.update_yaxes(tickformat=".0%", title="Sụt giảm từ đỉnh")
    st.plotly_chart(bo_cuc(fig, 300), width="stretch")
    cach_doc("Mức giảm so với đỉnh gần nhất; đáy càng sâu thì càng khó nắm giữ.")
    if chon:
        tn = kt.loi_suat_theo_nam({t: chuoi[t] for t in chon})
        fig = px.bar(tn.reset_index(names="nam").melt(id_vars="nam"), x="nam", y="value", color="variable", barmode="group",
                     labels={"value": "Lợi suất năm", "nam": "", "variable": ""}, color_discrete_sequence=MAU)
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Lợi suất kép từng năm dương lịch; năm đầu và năm cuối có thể không đủ 12 tháng.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Tách đóng góp (ablation)**")
        thu_tu = ["Chia đều toàn bộ nhóm đủ điều kiện", "Lọc + Chia đều", "Lọc + Sharpe cao nhất", "Cấu hình hiện tại"]
        ab = kt.bang_ablation(hq, thu_tu, pha)
        fig = px.bar(ab, x="chien_luoc", y="cagr", text_auto=".1%", color_discrete_sequence=[NAVY], labels={"cagr": "CAGR", "chien_luoc": ""})
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Mỗi cột thêm một tầng: chia đều mọi mã → thêm bộ lọc → thêm tối ưu → thêm công tắc M. Chênh giữa hai cột liền nhau là đóng góp của tầng đó.")
    with c2:
        st.markdown("**Sharpe kỳ vọng vs thực hiện**")
        x = sg[sg["chien_luoc"].isin(["Cấu hình hiện tại", "Lọc + Rủi ro thấp nhất"])].dropna(subset=["sharpe_thuc_hien", "sharpe_ky_vong"])
        fig = px.scatter(x, x="sharpe_ky_vong", y="sharpe_thuc_hien", color="pha", symbol="chien_luoc", hover_name="thang",
                         labels={"sharpe_ky_vong": "Sharpe kỳ vọng lúc tối ưu", "sharpe_thuc_hien": "Sharpe thực hiện 12 tháng sau"},
                         color_discrete_sequence=[NAVY, CAM])
        mx = float(np.nanmax(np.abs(x[["sharpe_ky_vong", "sharpe_thuc_hien"]].values))) if len(x) else 1.0
        fig.add_scatter(x=[-mx, mx], y=[-mx, mx], mode="lines", line=dict(color=XAM, dash="dot"), name="y = x")
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Điểm nằm dưới đường chéo: tối ưu hoá đã hứa nhiều hơn làm được (suy giảm ngoài mẫu; Michaud, 1989).")
    st.markdown("**Độ nhạy phí**")
    hien_bang(kq("kiem_thu_do_nhay_phi.csv")[["chien_luoc", "phi", "cagr", "sharpe", "sut_giam_lon_nhat"]].style.format(
        {"phi": "{:.1%}", "cagr": "{:.2%}", "sharpe": "{:.2f}", "sut_giam_lon_nhat": "{:.1%}"}), hide_index=True, width="stretch")
    st.markdown("**Bốn sai lệch**")
    hien_bang(kq("kiem_thu_sai_lech.csv"), hide_index=True, width="stretch")
    with st.expander("Nhật ký tái cân bằng (các chiến lược của pipeline)"):
        hien_bang(kq("kiem_thu_nhat_ky.csv"), hide_index=True, width="stretch")
    de_hieu("Kiểm thử walk-forward giả lập đúng những gì một người có thể biết tại từng thời điểm: chỉ dùng BCTC đã công bố và giá tới tháng "
            "trước. Pha 'dữ liệu mới' quan trọng nhất vì không dùng để chọn tham số. Có dữ liệu mới thật: chạy tai_du_lieu.py --cap_nhat "
            "rồi chay_pipeline.py thì kết quả tự kéo dài.")


# ============================================================ TAB 6
def cong_tac_m_chi_tiet(ch: dict, tt: dict) -> None:
    """Công tắc thị trường M: nó là gì, lịch sử bật/tắt và kiểm chứng (nguyên tắc 4 của triết lý)."""
    lsm, kc = kq("cong_tac_m_lich_su.csv"), tt.get("cong_tac_m")
    if not len(lsm) or not kc:
        return
    n = ch["khuyen_nghi"]["ma_thang_cong_tac"]
    with st.expander(f"Công tắc M là gì, vì sao cần, và nó đã hoạt động ra sao ({kc['thang_dau']} → {kc['thang_cuoi']})", expanded=True):
        st.markdown(f"**Luật:** đầu mỗi tháng, so VN-Index cuối tháng trước với trung bình {n} tháng gần nhất (MA{n}). Trên MA thì **BẬT** "
                    "(được phép Mua), dưới MA thì **TẮT** (không mua mới, mã đang giữ vẫn giữ). Chỉ dùng giá đã biết nên không nhìn trước. "
                    "**Vì sao:** triết lý giá trị–chất lượng chọn *mã nào*; công tắc M trả lời *khi nào giải ngân*, tương ứng bước 'vĩ mô / "
                    "chọn thời điểm' của quy trình đầu tư. Độ dài MA10 lấy theo Faber (2007), không dò.")
        x = lsm.copy()
        x["thang"] = pd.PeriodIndex(x["thang"], freq="M").to_timestamp()
        fig = go.Figure()
        tat = x[~x["bat"].astype(bool)]
        for t in tat["thang"]:
            fig.add_vrect(x0=t, x1=t + pd.offsets.MonthEnd(1), fillcolor=DO, opacity=0.10, line_width=0)
        fig.add_scatter(x=x["thang"], y=x["vnindex_cuoi_thang_truoc"], name="VN-Index (cuối tháng trước)", line=dict(color=NAVY, width=2))
        fig.add_scatter(x=x["thang"], y=x["ma_thang_truoc"], name=f"MA{n} tháng", line=dict(color=CAM, width=2, dash="dash"))
        fig.update_yaxes(title="Điểm")
        st.plotly_chart(bo_cuc(fig, 340), width="stretch")
        cach_doc("Vùng tô đỏ nhạt là các tháng công tắc M TẮT (không Mua mới). Đường xanh cắt xuống dưới đường cam là lúc công tắc tắt.")
        a, b = kc["theo_cong_tac_m"], kc["mua_va_giu_vnindex"]
        bang = pd.DataFrame({"Chỉ tiêu": ["CAGR", "Sharpe", "Sụt giảm lớn nhất", "1 đồng thành"],
                             "Theo công tắc M (giữ VN-Index khi BẬT, gửi tiền Rf khi TẮT)": [pct(a["cagr"]), so(a["sharpe"]), pct(a["sut_giam_lon_nhat"]), so(a["gia_tri_1_dong"])],
                             "Mua và giữ VN-Index": [pct(b["cagr"]), so(b["sharpe"]), pct(b["sut_giam_lon_nhat"]), so(b["gia_tri_1_dong"])]})
        hien_bang(bang, hide_index=True, width="stretch")
        st.markdown(f"Công tắc BẬT {so(kc['so_thang_bat'], 0)}/{so(kc['so_thang'], 0)} tháng ({pct(kc['ty_le_bat'], 0)}), đổi trạng thái "
                    f"{kc['so_lan_doi_trang_thai']} lần. Lợi suất VN-Index bình quân tháng khi BẬT {pct(kc['ls_tb_thang_khi_bat'], 2)}, khi TẮT "
                    f"{pct(kc['ls_tb_thang_khi_tat'], 2)} (Welch p = {so(kc['p_welch_bat_vs_tat'], 2)}). "
                    "**Cách hiểu:** công tắc M chủ yếu để **giảm mức sụt giảm** khi thị trường đi xuống, không hứa tăng lợi suất; "
                    "p lớn nghĩa là chưa đủ bằng chứng thống kê. VN-Index là chỉ số giá (không gồm cổ tức).")


def xem_thu_m(knr: pd.DataFrame, ch: dict) -> None:
    """Ô xem thử GIẢ ĐỊNH công tắc M bật: cùng luật, chỉ bỏ qua điều kiện (6). Không đổi khuyến nghị thật."""
    if not st.checkbox("🔎 Xem thử nếu công tắc M BẬT (GIẢ ĐỊNH)", key="xem_thu_m"):
        return
    x = kn.xem_thu_m_bat(knr, ch["khuyen_nghi"])
    mua = x[x["khuyen_nghi"] == "Mua"]
    st.info(f"**GIẢ ĐỊNH, không phải khuyến nghị thật.** Giữ nguyên 5 điều kiện còn lại của từng mã, chỉ coi điều kiện (6) là đạt. "
            f"Khi đó robot sẽ xếp **{len(mua)} mã Mua**, {so((x['khuyen_nghi'] == 'Giữ').sum(), 0)} Giữ, "
            f"{so((x['khuyen_nghi'] == 'Tránh').sum(), 0)} Tránh. Khuyến nghị thật vẫn là {(knr['khuyen_nghi'] == 'Mua').sum()} Mua vì thị trường chung đang dưới MA10.")
    if len(mua):
        hien = mua[["ma", "ten", "san", "ly_do"] + list(kn.TEN_DK)[1:5]].rename(columns=kn.TEN_DK)
        hien_bang(hien.rename(columns={"ma": "Mã", "ten": "Tên", "san": "Sàn", "ly_do": "Lý do (giả định M bật)"}).sort_values("Mã"),
                     hide_index=True, width="stretch")
        cach_doc("Đây là danh sách 'chờ tín hiệu': các mã đã đạt điều kiện doanh nghiệp/rủi ro/kỹ thuật, chỉ còn chờ thị trường chung "
                 "vượt lại MA10. Chúng không nhất thiết trùng các mã của danh mục tối ưu (trang 4) vì robot dùng luật khác bộ lọc.")


def tab_khuyen_nghi() -> None:
    dau_tab(6)
    st.header("Dự báo & Khuyến nghị")
    ch, tt = cau_hinh(), kq_json("tom_tat.json")
    st.markdown(f"**{kn.CANH_BAO}**")
    knr = kq("khuyen_nghi.csv")
    m = tt["robot"]["cong_tac_m"]
    dem = knr["khuyen_nghi"].value_counts()
    c = st.columns(4)
    kpi(c[0], "Công tắc M", "BẬT" if m["bat"] else "TẮT", f"VN-Index {so(m['vnindex'])} vs MA{ch['khuyen_nghi']['ma_thang_cong_tac']} {so(m['ma'])}")
    for i, kk in enumerate(["Mua", "Giữ", "Tránh"], 1):
        kpi(c[i], kk, so(dem.get(kk, 0), 0), f"tháng {tt['robot']['thang']}")
    if not m["bat"]:
        st.warning("Công tắc M đang TẮT (VN-Index dưới MA10 tháng): theo luật, robot không đưa ra khuyến nghị Mua cho mã nào. "
                   "Các mã vẫn được xếp Giữ/Tránh; khi VN-Index vượt lại MA10 thì lệnh Mua tự mở lại.")
    cong_tac_m_chi_tiet(ch, tt)
    if not m["bat"]:
        xem_thu_m(knr, ch)
    st.markdown("**Luật cố định:** (1) thanh khoản ≥ ngưỡng [bắt buộc]; (2) F-Score ≥ 7/9; (3) đạt Buffett 4/4; (4) beta ≤ 1,3 và Sharpe 36T ≥ "
                "Sharpe VN-Index; (5) giá > MA50 và RSI < 70; (6) công tắc M bật. **Mua** = (1), (6) và ≥ 3 trong (2)–(5); **Tránh** = không đạt "
                "(1) hoặc F-Score ≤ 2/9; còn lại **Giữ**. Doanh nghiệp tài chính: không áp dụng (2), (3).")
    c = st.columns(3)
    kn_l = c[0].multiselect("Khuyến nghị", ["Mua", "Giữ", "Tránh"], default=["Mua", "Giữ"], key="kn_loc")
    san_l = c[1].multiselect("Sàn", sorted(knr["san"].dropna().unique()), key="kn_san")
    tim = c[2].text_input("Tìm mã", key="kn_tim")
    x = knr[knr["khuyen_nghi"].isin(kn_l)]
    if san_l:
        x = x[x["san"].isin(san_l)]
    if tim:
        x = x[x["ma"].str.contains(tim.upper())]
    hien = x[["ma", "ten", "san", "khuyen_nghi", "ly_do"] + list(kn.TEN_DK)].rename(columns=kn.TEN_DK)
    hien["khuyen_nghi"] = hien["khuyen_nghi"].map({"Mua": "🟢 Mua", "Giữ": "🟡 Giữ", "Tránh": "🔴 Tránh"})
    hien_bang(hien.sort_values("ma"), hide_index=True, width="stretch")
    tai_bang(x, "khuyen_nghi", "kn", excel=True)
    st.subheader("Kiểm chứng robot bằng lợi suất năm sau")
    nh = kq("kiem_chung_robot_nhom.csv")
    if len(nh):
        hien_bang(nh[nh["nam"].astype(str) == "Gộp"], hide_index=True, width="stretch")
        fig = px.bar(nh[nh["nam"].astype(str) != "Gộp"], x="nam", y="ls_tb", color="khuyen_nghi", barmode="group",
                     color_discrete_map={"Mua": XANH, "Giữ": VANG, "Tránh": DO}, labels={"ls_tb": "Lợi suất bình quân năm sau", "nam": ""})
        st.plotly_chart(bo_cuc(fig, 320), width="stretch")
        cach_doc("Nếu robot có ích, cột xanh (Mua) phải cao hơn cột đỏ (Tránh) ở hầu hết các năm; năm không có cột xanh là năm không có mã Mua.")
        hien_bang(kq("kiem_chung_robot.csv"), hide_index=True, width="stretch")
    st.subheader("Mô hình dự báo lợi suất tháng (chỉ tham khảo)")
    d = kq_json("du_bao.json")
    if d:
        mh = d["mo_hinh"]
        bang = pd.DataFrame({ten: {"RMSE train": v["train"]["rmse"], "RMSE test": v["test"]["rmse"], "MAE test": v["test"]["mae"],
                                   "R² ngoài mẫu so với ngây thơ": v["test"]["r2_so_voi_ngay_tho"], "IC hạng bình quân": v.get("ic_tb"),
                                   "Top − bottom 10%/tháng": v.get("top_bottom_tb_thang")}
                             for ten, v in {"Random Forest": mh["random_forest"], "Hồi quy tuyến tính": mh["hoi_quy_tuyen_tinh"],
                                            "Ngây thơ (TB lịch sử)": mh["ngay_tho"]}.items()}).T
        hien_bang(bang.style.format("{:.4f}", na_rep="–"), width="stretch")
        lay_mau = d.get("so_qs_train_truoc_lay_mau", 0) > d["so_qs_train"]
        st.markdown(f"**Kết luận:** {d.get('ket_luan', '')} Train {d['thang_train'][0]}→{d['thang_train'][1]} ({so(d['so_qs_train'], 0)} quan sát"
                    f"{', lấy mẫu ngẫu nhiên seed cố định từ ' + so(d['so_qs_train_truoc_lay_mau'], 0) if lay_mau else ''}), "
                    f"test {d['thang_test'][0]}→{d['thang_test'][1]} ({so(d['so_qs_test'], 0)}), cách 1 tháng. Gu, Kelly & Xiu (2020): cải thiện "
                    "ngoài mẫu của học máy thường nhỏ.")
        ds_ = kq("du_bao_do_sau.csv")
        if len(ds_):
            ds_ = ds_.rename(columns={"rmse_train": "Tập huấn luyện", "rmse_test": "Tập kiểm tra"})
            fig = px.line(ds_.melt(id_vars="do_sau"), x="do_sau", y="value", color="variable", markers=True,
                          labels={"do_sau": "Độ sâu cây tối đa", "value": "RMSE", "variable": ""}, color_discrete_sequence=[NAVY, CAM])
            st.plotly_chart(bo_cuc(fig, 300), width="stretch")
            cach_doc("Sai số train giảm khi cây sâu hơn; nếu sai số test không giảm theo thì cây sâu đang học thuộc nhiễu (quá khớp).")
        ic = kq("du_bao_ic_thang.csv")
        if len(ic):
            fig = px.bar(ic, x="thang", y="ic_rf", labels={"ic_rf": "IC hạng (Random Forest)", "thang": ""}, color_discrete_sequence=[NAVY])
            st.plotly_chart(bo_cuc(fig, 260), width="stretch")
            cach_doc("IC = tương quan hạng giữa dự báo và lợi suất thực mỗi tháng; quanh 0 nghĩa là dự báo không giúp xếp hạng.")
    st.subheader("Giới hạn")
    for g in ktt.GIOI_HAN:
        st.markdown(f"- {g}")


# ============================================================ TAB 7
def gui_cau(cau: str) -> None:
    st.session_state["cau_cho"] = cau


def tab_hoi_dap() -> None:
    dau_tab(7)
    st.header("Hỏi đáp")
    st.caption("Chatbot bằng LUẬT: không gọi AI bên ngoài, không cần khoá, mọi con số lấy từ kết quả đã tính (ket_qua/, data/). "
               "Hỏi được nhiều mã và nhiều ý trong một câu; nhớ ngữ cảnh câu trước.")
    cols = st.columns(4)
    for i, c in enumerate(ktt.CAU_MAU):
        cols[i % 4].button(c, key=f"mau_{i}", on_click=gui_cau, args=(c,), width="stretch")
    cau = st.chat_input("Nhập câu hỏi, ví dụ: So sánh FPT và HPG về beta và F-Score")
    cau = cau or st.session_state.pop("cau_cho", None)
    if cau:
        kqh = hd.tra_loi(cau, kho_chatbot(), st.session_state["ngu_canh"])
        st.session_state["chat"].append((cau, kqh["van_ban"], hd.mo_ta_hieu(kqh), kqh["so_lieu"]))
    if st.button("Xoá hội thoại", key="xoa_chat"):
        st.session_state["chat"], st.session_state["ngu_canh"] = [], {}
    for cau_, tl, hieu, so_lieu in st.session_state["chat"][-8:]:
        with st.chat_message("user"):
            st.markdown(cau_)
        with st.chat_message("assistant"):
            st.markdown(tl)
            with st.expander("Bot đã hiểu câu hỏi thế nào"):
                st.markdown(hieu)
                if so_lieu:
                    hien_bang(pd.DataFrame(so_lieu)[["nhan", "chuoi", "nguon"]], hide_index=True, width="stretch")
    st.caption(kn.CANH_BAO)


# ============================================================ khung trang
def main() -> None:
    khoi_tao_trang_thai()
    with st.sidebar:
        st.markdown("### VN-Advisor")
        st.toggle("Giải thích dễ hiểu", key="de_hieu")
        tt = kq_json("tom_tat.json")
        st.caption(f"Dữ liệu giá tới {tt.get('thong_tin', {}).get('ngay_du_lieu_cuoi', '–')}; tháng phân tích {tt.get('loc', {}).get('thang', '–')}.")
        st.caption(cau_hinh()["du_an"]["canh_bao"])
        da = cau_hinh()["du_an"]
        st.markdown(f"**{da['nhom']}** · {da['hoc_phan']}")
        st.markdown("\n".join(f"- {ten} ({mssv})" for ten, mssv in da["thanh_vien"]))
    if "trang" not in st.session_state:
        st.session_state["trang"] = TRANG[0]
    st.radio("Trang", TRANG, horizontal=True, key="trang", label_visibility="collapsed")
    i = TRANG.index(st.session_state["trang"])
    [tab_gioi_thieu, tab_du_lieu, tab_tra_cuu, tab_bo_loc, tab_danh_muc, tab_kiem_thu, tab_khuyen_nghi, tab_hoi_dap][i]()
    mien_tru()


main()
