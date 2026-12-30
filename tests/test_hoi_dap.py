"""Kiểm chatbot: ≥ 80 câu (≥ 25 câu ghép/nhiều mã, ≥ 10 câu "vì sao", ≥ 10 câu theo ngữ cảnh, ≥ 5 câu có mã
3 chữ trùng từ thường). Đạt khi ≥ 95% câu nhận đúng ý định và mã; 100% câu trả lời có ≥ 2 con số thật (truy được nguồn);
hieu("Phân tích FPT và HPG năm 2024, so sánh beta") ra 2 mã và ≥ 2 ý định.

Mỗi câu: (câu hỏi, ý định phải có, mã đúng, nhãn loại). "Ý định phải có" so với tập {ý định chính} ∪ {khía cạnh} của bot."""
import pytest

from loi.du_lieu import DATA, KET_QUA
from loi.hoi_dap import Kho, hieu, tra_loi

pytestmark = pytest.mark.skipif(not (KET_QUA / "tom_tat.json").exists(), reason="cần chạy chay_pipeline.py trước")

G, V, T = "ghep", "vi_sao", "trung_tu"   # nhãn: câu ghép/nhiều mã, câu hỏi vì sao, mã trùng từ thường

DOC_LAP = [
    # ---- một mã, một ý
    ("Phân tích FPT", {"tong_quan"}, ["FPT"], set()),
    ("Tổng quan cổ phiếu HPG", {"tong_quan"}, ["HPG"], set()),
    ("Thanh khoản của VNM thế nào?", {"thanh_khoan"}, ["VNM"], set()),
    ("GTGD bình quân 60 phiên của MWG", {"thanh_khoan"}, ["MWG"], set()),
    ("Rủi ro của PNJ ra sao", {"rui_ro"}, ["PNJ"], set()),
    ("VaR 95% của SAB", {"rui_ro"}, ["SAB"], set()),
    ("Độ lệch chuẩn của DGC", {"rui_ro"}, ["DGC"], set()),
    ("RSI và MA50 của FPT", {"ky_thuat"}, ["FPT"], set()),
    ("Chỉ báo kỹ thuật của REE", {"ky_thuat"}, ["REE"], set()),
    ("Beta của HPG là bao nhiêu", {"capm"}, ["HPG"], set()),
    ("Alpha CAPM của VNM có ý nghĩa thống kê không", {"capm"}, ["VNM"], set()),
    ("F-Score của MCH năm 2024", {"fscore"}, ["MCH"], set()),
    ("Piotroski của TLG", {"fscore"}, ["TLG"], set()),
    ("F-Score của VCB", {"fscore"}, ["VCB"], set()),
    ("Buffett của NTP", {"buffett"}, ["NTP"], set()),
    ("Buffett của Hòa Phát", {"buffett"}, ["HPG"], set()),
    ("Sữa Việt Nam có đạt Buffett không", {"buffett"}, ["VNM"], set()),
    ("Có nên mua FPT không?", {"khuyen_nghi"}, ["FPT"], set()),
    ("Robot khuyến nghị gì cho GMD", {"khuyen_nghi"}, ["GMD"], set()),
    ("Khuyến nghị cho mã MVN", {"khuyen_nghi"}, ["MVN"], set()),
    # ---- chủ đề chung, không mã
    ("Top 5 mã Sharpe cao nhất", {"xep_hang"}, [], set()),
    ("Xếp hạng 10 mã ROE cao nhất", {"xep_hang"}, [], set()),
    ("Kết quả kiểm thử có thắng VN-Index không?", {"kiem_thu"}, [], set()),
    ("CAGR ngoài mẫu của chiến lược là bao nhiêu", {"kiem_thu"}, [], set()),
    ("Mô hình dự báo random forest có tốt hơn phương án ngây thơ không", {"du_bao"}, [], set()),
    ("F-Score có phân tách được lợi suất năm sau không", {"fscore"}, [], set()),
    ("Kiểm chứng robot năm sau có hiệu quả không", {"kiem_chung"}, [], set()),
    ("Định giá FCFF FCFE công ty ABC", {"dinh_gia"}, [], set()),
    ("Thị trường hiện nay công tắc M đang bật hay tắt", {"thi_truong"}, [], set()),
    ("Dữ liệu lấy từ nguồn nào, tải ngày nào", {"du_lieu"}, [], set()),
    ("Có bao nhiêu mã trong danh sách cổ phiếu ban đầu", {"du_lieu"}, [], set()),
    ("Giới hạn của ứng dụng là gì", {"gioi_han"}, [], set()),
    ("Kết quả này tin được không", {"gioi_han"}, [], set()),
    ("Phương pháp Markowitz dùng ở đây thế nào", {"phuong_phap"}, [], set()),
    ("Beta là gì", {"thuat_ngu"}, [], set()),
    ("Sharpe nghĩa là gì", {"thuat_ngu"}, [], set()),
    ("Hướng dẫn cách dùng web", {"huong_dan"}, [], set()),
    ("Lọc ROE > 20% và nợ trên tài sản < 40%", {"loc"}, [], set()),
    ("Nếu hạ ngưỡng thanh khoản xuống 0,5 tỷ thì còn bao nhiêu mã?", {"neu_thi"}, [], set()),
    ("Xây danh mục tối ưu vốn 1 tỷ", {"danh_muc"}, [], set()),
    # ---- câu hỏi "vì sao"
    ("Vì sao dùng Ledoit-Wolf và thu hẹp lợi suất kỳ vọng?", {"phuong_phap"}, [], {V}),
    ("Vì sao dùng BCTC từ tháng 5", {"phuong_phap"}, [], {V}),
    ("Tại sao loại ngân hàng khỏi F-Score", {"fscore"}, [], {V}),
    ("Vì sao robot khuyên tránh HPG", {"khuyen_nghi"}, ["HPG"], {V}),
    ("Vì sao FPT có beta như vậy", {"capm"}, ["FPT"], {V}),
    ("Tại sao VNM đạt Buffett", {"buffett"}, ["VNM"], {V}),
    ("Vì sao thanh khoản của NTP thấp", {"thanh_khoan"}, ["NTP"], {V}),
    ("Tại sao kiểm thử không thắng VN-Index trong giai đoạn dữ liệu mới", {"kiem_thu"}, [], {V}),
    ("Vì sao mô hình dự báo không tốt hơn ngây thơ", {"du_bao"}, [], {V}),
    ("Vì sao rủi ro của DGC cao", {"rui_ro"}, ["DGC"], {V}),
    ("Vì sao MCH có tỷ trọng 35% trong danh mục", {"giai_thich_ty_trong"}, ["MCH"], {V}),
    # ---- câu ghép / nhiều mã
    ("Phân tích FPT và HPG năm 2024, so sánh beta", {"tong_quan", "so_sanh", "capm"}, ["FPT", "HPG"], {G}),
    ("So sánh FPT, HPG, VNM về beta, F-Score và vì sao khuyến nghị khác nhau",
     {"so_sanh", "capm", "fscore", "khuyen_nghi"}, ["FPT", "HPG", "VNM"], {G, V}),
    ("So sánh hai mã fpt và hpg", {"so_sanh"}, ["FPT", "HPG"], {G}),
    ("So sánh rủi ro của PNJ với MWG", {"so_sanh", "rui_ro"}, ["PNJ", "MWG"], {G}),
    ("SAB vs VNM về thanh khoản", {"so_sanh", "thanh_khoan"}, ["SAB", "VNM"], {G}),
    ("F-Score của FPT và Buffett của HPG", {"fscore", "buffett"}, ["FPT", "HPG"], {G}),
    ("Beta của VNM; RSI của MWG", {"capm", "ky_thuat"}, ["VNM", "MWG"], {G}),
    ("Thanh khoản và rủi ro của REE", {"thanh_khoan", "rui_ro"}, ["REE"], {G}),
    ("Phân tích DGC rồi cho biết có nên mua không", {"tong_quan", "khuyen_nghi"}, ["DGC"], {G}),
    ("Lọc ROE>20% nợ<40% rồi xây danh mục tối ưu vốn 1 tỷ và giải thích tỷ trọng",
     {"loc", "danh_muc", "giai_thich_ty_trong"}, [], {G}),
    ("Kết quả kiểm thử thế nào, đồng thời dự báo có tốt hơn ngây thơ không", {"kiem_thu", "du_bao"}, [], {G}),
    ("Dữ liệu lấy từ đâu và giới hạn của ứng dụng", {"du_lieu", "gioi_han"}, [], {G}),
    ("So sánh F-Score của MCH, TLG và NTP", {"so_sanh", "fscore"}, ["MCH", "TLG", "NTP"], {G}),
    ("Khuyến nghị cho FPT, HPG và VCB", {"khuyen_nghi"}, ["FPT", "HPG", "VCB"], {G}),
    ("Beta của FPT và HPG", {"capm"}, ["FPT", "HPG"], {G}),
    ("So sánh VCB và Hòa Phát về rủi ro", {"so_sanh", "rui_ro"}, ["VCB", "HPG"], {G}),
    ("Phân tích GMD; so sánh với REE về beta", {"tong_quan", "so_sanh", "capm"}, ["GMD", "REE"], {G}),
    ("Thị trường đang thế nào và robot khuyến nghị bao nhiêu mã mua", {"thi_truong", "khuyen_nghi"}, [], {G}),
    ("Top 5 mã Sharpe cao nhất rồi xây danh mục", {"xep_hang", "danh_muc"}, [], {G}),
    ("Định giá công ty ABC và CAPM của FPT", {"dinh_gia", "capm"}, ["FPT"], {G}),
    ("Rủi ro và kỹ thuật của SAB, PNJ", {"rui_ro", "ky_thuat"}, ["SAB", "PNJ"], {G}),
    ("So sánh MCH với VNM về ROE và F-Score", {"so_sanh", "fscore"}, ["MCH", "VNM"], {G}),
    ("Thanh khoản của GMD và có nên mua GMD không", {"thanh_khoan", "khuyen_nghi"}, ["GMD"], {G}),
    ("Buffett của MWG, DGC và REE", {"buffett"}, ["MWG", "DGC", "REE"], {G}),
    ("Kiểm thử thắng VN-Index không và vì sao F-Score cao lại thua", {"kiem_thu"}, [], {G, V}),
    ("Phân tích Vinamilk và Thế Giới Di Động", {"tong_quan"}, ["VNM", "MWG"], {G}),
    # ---- mã 3 chữ trùng từ thường
    ("Thanh khoản của GAS", {"thanh_khoan"}, ["GAS"], {T}),
    ("Phân tích mã TOP", {"tong_quan"}, ["TOP"], {T}),
    ("Rủi ro cổ phiếu TIN", {"rui_ro"}, ["TIN"], {T}),
    ("Beta của mã THU", {"capm"}, ["THU"], {T}),
    ("Phân tích cổ phiếu CAN", {"tong_quan"}, ["CAN"], {T}),
    ("Thanh khoản của mã BOT", {"thanh_khoan"}, ["BOT"], {T}),
    ("Phân tích mã DAT", {"tong_quan"}, ["DAT"], {T}),
    ("Những mã đạt điều kiện lọc F-Score", {"loc"}, [], {T}),
    ("Thu hẹp lợi suất là gì", {"thuat_ngu"}, [], {T}),
]

# ---- chuỗi hội thoại: câu sau dựa vào ngữ cảnh câu trước (bộ nhớ ngữ cảnh)
CHUOI = [
    [("Phân tích FPT", {"tong_quan"}, ["FPT"]),
     ("Còn HPG thì sao?", {"tong_quan"}, ["HPG"]),
     ("Beta của nó bao nhiêu", {"capm"}, ["HPG"]),
     ("Vì sao vậy", {"capm"}, ["HPG"])],
    [("F-Score của MCH", {"fscore"}, ["MCH"]),
     ("còn TLG thì sao", {"fscore"}, ["TLG"]),
     ("Buffett thì sao", {"buffett"}, ["TLG"])],
    [("Rủi ro của PNJ", {"rui_ro"}, ["PNJ"]),
     ("Thế còn SAB?", {"rui_ro"}, ["SAB"]),
     ("Có nên mua không", {"khuyen_nghi"}, ["SAB"])],
    [("Lọc ROE > 15%", {"loc"}, []),
     ("Xây danh mục tối ưu vốn 500 triệu", {"danh_muc"}, []),
     ("Giải thích tỷ trọng", {"giai_thich_ty_trong"}, [])],
    [("So sánh FPT và MWG", {"so_sanh"}, ["FPT", "MWG"]),
     ("Về thanh khoản thì sao", {"thanh_khoan"}, ["FPT", "MWG"])],
]

CAU_DOI_CHIEU = "Phân tích FPT và HPG năm 2024, so sánh beta"


@pytest.fixture(scope="module")
def kho():
    return Kho()


def _y_nhan(kq: dict) -> set:
    return {y["y_dinh"] for y in kq["hieu"]["y"]} | {k for y in kq["hieu"]["y"] for k in y["khia_canh"]}


def _chay_tat_ca(kho):
    """Chạy mọi câu; trả list (câu, đúng?, kết quả)."""
    kq_ds = []
    for c, y, m, _ in DOC_LAP:
        kq = tra_loi(c, kho, {})
        kq_ds.append((c, y <= _y_nhan(kq) and set(kq["hieu"]["ma"]) == set(m), kq))
    for chuoi in CHUOI:
        nc = {}
        for c, y, m in chuoi:
            kq = tra_loi(c, kho, nc)
            ma_cuoi = kq["hieu"]["y"][-1]["ma"] if kq["hieu"]["y"] else []
            kq_ds.append((c, y <= _y_nhan(kq) and set(ma_cuoi) == set(m), kq))
    return kq_ds


@pytest.fixture(scope="module")
def ket_qua(kho):
    return _chay_tat_ca(kho)


def test_co_cau_bo_cau_hoi():
    assert len(DOC_LAP) + sum(len(c) for c in CHUOI) >= 80
    assert sum(G in x[3] for x in DOC_LAP) >= 25
    assert sum(V in x[3] for x in DOC_LAP) >= 10
    assert sum(len(c) - 1 for c in CHUOI) >= 10          # câu cần ngữ cảnh câu trước
    assert sum(T in x[3] for x in DOC_LAP) >= 5


def test_ty_le_hieu_dung(ket_qua):
    sai = [c for c, dung, _ in ket_qua if not dung]
    ty_le = 1 - len(sai) / len(ket_qua)
    assert ty_le >= 0.95, (f"{ty_le:.1%}", sai)


def test_moi_cau_tra_loi_co_it_nhat_2_so_that(ket_qua):
    thieu = [c for c, _, kq in ket_qua if len(kq["so_lieu"]) < 2]
    assert not thieu, thieu
    for c, _, kq in ket_qua:
        for s in kq["so_lieu"]:
            assert s["chuoi"] in kq["van_ban"], (c, s)                         # số hiển thị đúng như số ghi nhận
            ten = s["nguon"].split(";")[0].split(" ")[0].strip()      # tệp nguồn đứng đầu nhãn nguồn
            ten = ten.removeprefix("ket_qua/").removeprefix("data/")
            assert any(any(goc.glob(ten)) for goc in (KET_QUA, DATA, DATA.parent)), (c, s["nguon"])


def test_mau_tra_loi_bat_buoc(ket_qua):
    for c, _, kq in ket_qua:
        if kq["ham"]:
            for k in ["Kết luận", "Con số", "Vì sao", "Ý nghĩa", "Giới hạn"]:
                assert k in kq["van_ban"], (c, k)
            if len(kq["hieu"]["y"]) > 1:
                assert "Tóm tắt chung" in kq["van_ban"] and "1. " in kq["van_ban"]


def test_cau_doi_chieu(kho):
    h = hieu(CAU_DOI_CHIEU, kho.cac_ma, kho.biet_danh, kho.so_dk, {})
    assert set(h["ma"]) == {"FPT", "HPG"}
    assert len(set(h["y_dinh"])) >= 2
    assert all(y["nam"] == 2024 for y in h["y"])


def test_ngoai_pham_vi_goi_y_3_cau(kho):
    kq = tra_loi("chào bạn, hôm nay trời đẹp", kho, {})
    assert not kq["hieu"]["y"] and kq["van_ban"].count("|") >= 2 and len(kq["so_lieu"]) >= 2


def test_nguong_nguoi_dung_doi_ket_qua(kho):
    a = tra_loi("Nếu hạ ngưỡng thanh khoản xuống 0,5 tỷ thì còn bao nhiêu mã?", kho, {})
    b = tra_loi("Nếu tăng ngưỡng thanh khoản lên 5 tỷ thì còn bao nhiêu mã?", kho, {})
    so = lambda kq: [s["gia_tri"] for s in kq["so_lieu"] if "đủ điều kiện" in s["nhan"]]
    assert so(a) and so(b) and so(a)[-1] > so(b)[-1]
