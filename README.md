# VN-Advisor: trợ lý tư vấn đầu tư cổ phiếu dài hạn

Bài tập nhóm MFF4031 (UEL), **Nhóm 3**: Trịnh Tuyết Nhi (C25614090), Nguyễn Đắc Ngọc Hoan (C25614087), Nguyễn Thị Điệp (C25614086), Trần Tất Anh (C25614077), Trần Thị Tuyết Nhi (C25614091). Ứng dụng phục vụ học tập, dựa trên dữ liệu quá khứ, **không phải khuyến nghị đầu tư**.

## Triết lý đầu tư (công bố trước mọi bước phân tích)
**Đầu tư giá trị – chất lượng dài hạn, có kỷ luật định lượng.** Chỉ nắm giữ doanh nghiệp có tài chính lành mạnh và giao dịch được, phân bổ vốn để mỗi đơn vị rủi ro mang lại nhiều lợi suất nhất, chỉ giải ngân khi thị trường chung không trong xu hướng giảm, và chỉ tin những gì đã qua kiểm thử trên dữ liệu mới.

| # | Nguyên tắc | App thực hiện | Cơ sở |
|---|---|---|---|
| 1 | Doanh nghiệp tốt trước, giá sau | Lọc F-Score (9 tín hiệu BCTC) và 4 tiêu chí Buffett định lượng (ROE, nợ, biên lợi nhuận, dòng tiền); loại doanh nghiệp nợ cao. | Piotroski (2000); Hagstrom (2013) |
| 2 | Chỉ mua thứ bán được | Thanh khoản (giá trị giao dịch bình quân 60 phiên) là điều kiện BẮT BUỘC; người dùng tự nhập ngưỡng. | Chi phí giao dịch và trượt giá (Chan, 2009) |
| 3 | Đa dạng hoá theo rủi ro, không theo cảm tính | Tối ưu Markowitz với lợi suất kỳ vọng thu hẹp về CAPM, ma trận hiệp phương sai Ledoit-Wolf, sàn/trần tỷ trọng. | Markowitz (1952); Sharpe (1964); Michaud (1989); Ledoit & Wolf (2004) |
| 4 | Tôn trọng xu hướng thị trường chung | Công tắc M: VN-Index dưới đường trung bình 10 tháng thì robot không đưa ra lệnh Mua mới (vẫn Giữ/Tránh). | Bước 'vĩ mô / chọn thời điểm' trong quy trình ghép trường phái của bài giảng chương 3 |
| 5 | Kiểm chứng trước khi tin | Kiểm thử walk-forward không nhìn trước, có phí; tách dữ liệu học và dữ liệu mới; hiệu chỉnh kiểm định bội; công bố cả kết quả xấu. | Benjamini & Hochberg (1995); Newey & West (1987); DeMiguel, Garlappi & Uppal (2009) |
| 6 | Hợp với số vốn và khẩu vị | Người dùng nhập số vốn; chọn mục tiêu 'Rủi ro thấp nhất' (thận trọng) hoặc 'Sharpe cao nhất' (cân bằng); app quy ra số cổ phiếu theo lô 100. | Sharpe (1966); Markowitz (1952) |

**Không làm:** Không lướt sóng, không dự đoán giá ngắn hạn, không dùng đòn bẩy, không đặt lệnh thật; mô hình dự báo học máy chỉ để tham khảo vì không hơn phương án ngây thơ (Gu, Kelly & Xiu, 2020).

**Dùng trong thực tế:** Một lần mỗi năm vào tháng 5 (sau khi BCTC năm được công bố): mở web, nhập vốn và ngưỡng, xem danh sách lọc, danh mục và số cổ phiếu cần mua; mỗi tháng xem trạng thái công tắc M trước khi giải ngân thêm.

**Công tắc thị trường M** (nguyên tắc 4): VN-Index cuối tháng trước dưới trung bình 10 tháng thì robot không mở lệnh Mua mới. Lịch sử bật/tắt và kiểm chứng (so với mua và giữ VN-Index) ở `ket_qua/cong_tac_m_lich_su.csv`, `ket_qua/tom_tat.json` mục `cong_tac_m`, trang 6 của web.

## Tuyên bố sản phẩm
- **LÀM GÌ:** chọn một nhóm cổ phiếu niêm yết Việt Nam (HOSE, HNX, UPCoM) để nắm giữ dài hạn và đề xuất số cổ phiếu mua theo lô 100.
- **DÀNH CHO AI:** nhà đầu tư cá nhân dài hạn; sinh viên/học viên muốn hiểu quy trình định lượng.
- **PHƯƠNG PHÁP 7 BƯỚC:** (1) dữ liệu và kiểm tra chất lượng; (2) phân tích cơ bản, rủi ro, CAPM (Sharpe, 1964); (3) F-Score (Piotroski, 2000) và tiêu chí Buffett định lượng (Hagstrom, 2013); (4) sàng lọc theo ngưỡng người dùng nhập và xếp hạng; (5) danh mục tối ưu Markowitz (1952) với lợi suất kỳ vọng thu hẹp về CAPM và ma trận hiệp phương sai Ledoit-Wolf (2004); (6) kiểm thử walk-forward ngoài mẫu so với VN-Index và chia đều; (7) robot khuyến nghị theo luật và chatbot theo luật.
- **CAM KẾT:** số liệu thật có nguồn; kết quả xấu được trình bày thẳng (F-Score không phân tách lợi suất năm sau, dự báo học máy không hơn phương án ngây thơ); không gọi AI bên ngoài.

## Dữ liệu và điều kiện sử dụng
- Phạm vi: toàn bộ mã mà nguồn cung cấp trên HOSE, HNX, UPCoM (gồm mã đã huỷ niêm yết nếu nguồn còn giá), không giới hạn số mã; giá ngày từ 01/2016, BCTC năm từ 2010. Giới hạn duy nhất là các ngưỡng người dùng nhập (thanh khoản, số tháng dữ liệu...).
- Nguồn: API công khai VNDirect (danh sách mã, giá, BCTC, cổ tức), KBS (VN-Index), Vietcap (ngành ICB). Đây là các nguồn mà thư viện vnstock dùng; vnstock không cài được vào môi trường Python của máy nên gọi thẳng API (xem `NHAT_KY_QUYET_DINH.md`).
- **Điều kiện: dữ liệu chỉ dùng cho mục đích học tập/cá nhân, không thương mại.** Thời điểm tải, số mã theo sàn, mã băm SHA256 từng tệp ghi trong `data/metadata.json`.
- Giả định: Rf = 4,86%/năm (GIẢ ĐỊNH); phí giao dịch 0,3% mỗi chiều trên phần thay đổi; vốn 1 tỷ đồng; định giá FCFF/FCFE "Công ty ABC" là MINH HOẠ.

## Cách chạy từng phần (Windows, PyCharm đã tạo .venv)
```
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```
| Việc | Lệnh | Ghi chú |
|---|---|---|
| Web 8 trang | `.venv\Scripts\python.exe -m streamlit run app.py` | Chỉ đọc `data/`, `ket_qua/`; tính nhẹ |
| Tải dữ liệu | `.venv\Scripts\python.exe tai_du_lieu.py --toi_da_phut 7` | Lặp lệnh tới khi in `HOÀN THÀNH 100%` (tiếp tục từ cache `data_tho/`) |
| Tính toàn bộ | `.venv\Scripts\python.exe chay_pipeline.py` | Vài phút, ghi `ket_qua/` và `ket_qua/danh_sach_tep.json` |
| Kiểm thử | `.venv\Scripts\python.exe -m pytest -q` | Gồm `tests/test_nghiem_thu.py` (6 bài trên dữ liệu thật) |
| Notebook Colab | `.venv\Scripts\python.exe tao_notebook.py` | Tạo `GIAO_NOP\2_COLAB\VN_Advisor_Colab.ipynb` + `du_lieu_colab.zip`; thêm `--chay` để chạy thử |
| PPT, Word | `.venv\Scripts\python.exe tao_tai_lieu.py` | Đọc số từ `ket_qua/`, không gõ tay; ghi vào `GIAO_NOP\3_TAI_LIEU` |
| Gói nộp | `.venv\Scripts\python.exe dong_goi.py` | Tạo `GIAO_NOP/` và `GIAO_NOP/HUONG_DAN_NOP.md` |

Trong gói nộp, `tai_du_lieu.py` và `chay_pipeline.py` nằm ở `quy_trinh/`; chạy từ thư mục gốc: `python quy_trinh/chay_pipeline.py`.

## Cập nhật dữ liệu mới
1. `.venv\Scripts\python.exe tai_du_lieu.py --toi_da_phut 7` (tải vào bộ nhớ đệm `data_tho/`, lặp lệnh tới khi in `HOÀN THÀNH 100%`; lần sau có thể dùng `--cap_nhat` để chỉ tải phần mới). Bộ nhớ đệm không nằm trong sản phẩm nên lần đầu tải lại từ đầu sẽ mất nhiều thời gian.
2. `.venv\Scripts\python.exe chay_pipeline.py`
3. `.venv\Scripts\python.exe -m pytest -q`
4. `.venv\Scripts\python.exe tao_notebook.py`, `tao_tai_lieu.py`, `dong_goi.py` để làm mới notebook, PPT, Word và gói nộp.

Mọi tham số (ngưỡng lọc, sàn/trần tỷ trọng, phí, mốc cắt, seed) nằm trong `cau_hinh.yaml`.

## Cấu trúc thư mục
| Thư mục/tệp | Nội dung |
|---|---|
| `app.py` | Web Streamlit 8 trang: Giới thiệu & Phương pháp (triết lý trước, rồi 7 bước), Dữ liệu & Chất lượng, Tra cứu mã, Bộ lọc, Danh mục, Kiểm thử, Dự báo & Khuyến nghị, Hỏi đáp |
| `loi/` | 10 mô-đun dùng chung cho web, pipeline, notebook: `du_lieu`, `chat_luong`, `chi_so`, `loc`, `danh_muc`, `kiem_thu`, `du_bao`, `khuyen_nghi`, `hoi_dap`, `kien_thuc` |
| `data/` | Dữ liệu đã ghép (parquet tách theo sàn/giai đoạn), `metadata.json`, `chat_luong.csv` |
| `ket_qua/` | Kết quả tính toán; danh sách tệp hợp lệ trong `danh_sach_tep.json` |
| `cau_hinh.yaml` | Tham số |
| `tai_du_lieu.py`, `chay_pipeline.py` | Tải dữ liệu, tính toán nặng |
| `tao_notebook.py`, `tao_tai_lieu.py`, `dong_goi.py` | Tạo notebook Colab, PPT/Word, gói nộp |
| `tests/` | Kiểm thử từng bước và nghiệm thu |
| `tai_lieu/` | Hình biểu đồ cho PPT/Word và ảnh chụp web (`anh_web_*.png`) |
| `GIAO_NOP/` | Gói nộp: `1_WEB_UPLOAD` (tải lên GitHub), `2_COLAB`, `3_TAI_LIEU`, `HUONG_DAN_NOP.md` (lấy link web cố định qua Streamlit Cloud, hoặc Hugging Face Spaces không cần GitHub) |
| `tai_lieu_gv/` | Tài liệu giảng viên (chỉ đọc) |

## Tài liệu tham khảo
Markowitz (1952); Sharpe (1964); Sharpe (1966); Fama & French (1993); Piotroski (2000); Hagstrom (2013); Chan (2009); Jegadeesh & Titman (1993); Michaud (1989); Ledoit & Wolf (2004); DeMiguel, Garlappi & Uppal (2009); Benjamini & Hochberg (1995); Newey & West (1987); Gu, Kelly & Xiu (2020). Danh mục đầy đủ theo APA 7 trong tệp Word.
