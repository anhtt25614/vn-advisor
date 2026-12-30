# VN-Advisor

Ứng dụng web sàng lọc cổ phiếu và xây dựng danh mục đầu tư dài hạn trên HOSE, HNX và UPCoM.

Nhóm 3, lớp FinTech C25, học phần Phân tích đầu tư chứng khoán tự động (261MFF403101), Trường Đại học Kinh tế - Luật: Trịnh Tuyết Nhi (C25614090), Nguyễn Đắc Ngọc Hoan (C25614087), Nguyễn Thị Điệp (C25614086), Trần Tất Anh (C25614077), Trần Thị Tuyết Nhi (C25614091).

Web: https://vn-advisor-uel-fintech-c25-nhom3.streamlit.app

Ứng dụng phục vụ học tập, dựa trên dữ liệu quá khứ, không phải khuyến nghị đầu tư.

## Ứng dụng làm gì

1. Đọc giá, chỉ số và báo cáo tài chính năm, chạy 15 phép kiểm chất lượng.
2. Lọc theo thanh khoản, F-Score (Piotroski, 2000) và bốn tiêu chí Buffett (Hagstrom, 2013). Người dùng sửa được mọi ngưỡng.
3. Chia vốn theo Markowitz (1952) với sàn 5%, trần 40%, quy ra số cổ phiếu theo lô 100.
4. Kiểm thử từng tháng từ 5/2018, trừ phí 0,3%, có công tắc thị trường M (Faber, 2007), so với VN-Index và cách chia đều.
5. Trả lời câu hỏi bằng luật viết sẵn, không gọi mô hình AI khi chạy.

Kết quả hiện tại hơn VN-Index trên dữ liệu 2021–2026 nhưng chưa có ý nghĩa thống kê, phụ thuộc nhiều vào việc chọn mã đúng tháng 5, và thua VN-Index từ đầu năm 2025. Trang 5 của web nêu đủ các con số.

## Chạy trên máy

Cần Python 3.10 trở lên.

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Trên Windows có thể bấm đúp `MO_WEB.bat` sau khi cài thư viện.

## Tính lại kết quả

Bấm đúp `CAP_NHAT_KET_QUA.bat`, hoặc chạy lần lượt:

```
python tai_du_lieu.py --cap_nhat
python chay_pipeline.py
python phan_tich_bo_sung.py
python -m pytest -q
```

Bỏ qua dòng đầu thì dữ liệu giữ nguyên và kết quả trùng với báo cáo. Lần tải đầu tiên lâu vì bộ nhớ đệm `data_tho/` không nằm trong kho mã. Nhật ký từng bước ghi ở `ket_qua/nhat_ky_chay.txt`.

`VN_Advisor_Colab.ipynb` tính lại các số chính trên Google Colab: dán đường dẫn kho mã vào ô dữ liệu rồi chọn Chạy tất cả.

## Thư mục

| Tên | Nội dung |
|---|---|
| `app.py` | Web tám trang |
| `loi/` | Các hàm dùng chung cho web, phần tính và notebook |
| `tai_du_lieu.py` | Tải và ghép dữ liệu |
| `chay_pipeline.py` | Kiểm chất lượng, chấm điểm, tối ưu, kiểm thử, ghi `ket_qua/` |
| `phan_tich_bo_sung.py` | Độ nhạy tham số, kết quả từng giai đoạn, tác động của từng sửa đổi |
| `doi_chieu_hoc_phan.py` | So dữ liệu với hai tệp Excel của học phần (tệp Excel không kèm theo) |
| `cau_hinh.yaml` | Tham số |
| `data/`, `ket_qua/` | Dữ liệu đã ghép và kết quả tính |
| `tests/` | Kiểm thử tự động |

## Dữ liệu

Nguồn là API công khai của VNDirect, KBS và Vietcap, cũng là các nguồn mà thư viện vnstock dùng. Dữ liệu chỉ dùng cho học tập, không thương mại, không phân phối lại. Thời điểm tải và mã băm từng tệp ghi ở `data/metadata.json`.

Các số giả định: lãi suất phi rủi ro 4,86%/năm, phí 0,3%, vốn 1 tỷ đồng, lỗ 30% khi mã đang giữ ngừng giao dịch hẳn.
