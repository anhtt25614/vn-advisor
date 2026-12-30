"""Kiểm web: AppTest từng trang (8 trang) chạy không lỗi, có dòng miễn trừ, có tiêu đề bước phương pháp và bước quy trình;
đổi ngưỡng ở Bộ lọc thì kết quả đổi; hỏi chatbot trên web ra câu trả lời có khối "Bot đã hiểu"."""
import pytest

from loi.du_lieu import GOC, KET_QUA

pytestmark = pytest.mark.skipif(not (KET_QUA / "tom_tat.json").exists(), reason="cần chạy chay_pipeline.py trước")

MIEN_TRU = "không phải khuyến nghị đầu tư"


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(GOC / "app.py"), default_timeout=600)


def _chu(at) -> str:
    """Toàn bộ chữ hiển thị (markdown, caption, info, warning, success, tiêu đề)."""
    phan = []
    for loai in ("markdown", "caption", "info", "warning", "success", "error", "title", "header", "subheader"):
        phan += [str(x.value) for x in getattr(at, loai)]
    return " ".join(phan)


@pytest.fixture(scope="module")
def at():
    a = _app().run()
    assert not a.exception, [e.value for e in a.exception]
    return a


def test_tung_trang_khong_loi(at):
    from app import BUOC_TAB, TRANG
    for i, ten in enumerate(TRANG):
        at.radio(key="trang").set_value(ten).run()
        assert not at.exception, (ten, [e.value for e in at.exception])
        chu = _chu(at)
        assert MIEN_TRU in chu, ten
        assert BUOC_TAB[i][0] in chu, ten
        if i == len(TRANG) - 1:
            assert len(at.chat_input) == 1 and len(at.button) >= 4, ten       # ô chat và các nút câu hỏi mẫu bấm được
        elif i > 0:
            assert len(at.dataframe) + len(at.get("plotly_chart")) > 0, ten


def test_trang_gioi_thieu_co_cam_ket_va_7_buoc(at):
    at.radio(key="trang").set_value("0 · Giới thiệu & Phương pháp").run()
    chu = _chu(at)
    for k in ["LÀM GÌ", "DÀNH CHO AI", "CAM KẾT", "học tập"]:
        assert k in chu, k
    assert "vnstock" in chu or "VNDirect" in chu


def test_doi_nguong_doi_ket_qua(at):
    at.radio(key="trang").set_value("3 · Bộ lọc cổ phiếu").run()
    truoc = _chu(at)
    at.number_input(key="dk_gtgd").set_value(10.0).run()
    assert not at.exception, [e.value for e in at.exception]
    sau = _chu(at)
    assert truoc != sau
    at.number_input(key="dk_gtgd").set_value(1.0).run()


def test_hoi_dap_tren_web(at):
    at.radio(key="trang").set_value("7 · Hỏi đáp").run()
    at.chat_input[0].set_value("So sánh FPT và HPG về beta").run()
    assert not at.exception, [e.value for e in at.exception]
    chu = _chu(at)
    assert any("Bot đã hiểu" in e.label for e in at.expander)
    assert "FPT" in chu and "HPG" in chu and "Kết luận" in chu
    at.button(key="mau_0").click().run()                                       # bấm câu hỏi mẫu
    assert not at.exception, [e.value for e in at.exception]
    assert sum("Bot đã hiểu" in e.label for e in at.expander) == 2
