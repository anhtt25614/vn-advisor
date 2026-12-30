"""Kho kiến thức cố định cho chatbot: từ khoá ý định, từ thường dễ nhầm với mã, biệt danh công ty, thuật ngữ, phương pháp.

Văn bản ở đây chỉ là khung giải thích; mọi CON SỐ trong câu trả lời do hoi_dap.py lấy từ ket_qua/ và data/.
Chỉ trích dẫn tài liệu có trong danh mục nguồn ở cau_hinh.yaml (du_an.can_cu).
Các bảng căn cứ (ngưỡng, mốc thời gian) đọc từ cau_hinh.yaml (du_an.can_cu) để web, PPT, Word và báo cáo dùng chung.
"""
import re

import pandas as pd

# Ý định -> từ khoá (đã bỏ dấu, chữ thường). Thứ tự không quan trọng: một đoạn câu có thể mang nhiều ý định.
Y_DINH = {
    "ngan_han": ["luot song", "luot t", "lai nhanh", "loi nhanh", "kiem loi nhanh", "an nhanh", "trong tuan", "tuan nay", "tuan toi", "tuan sau",
                 "hom nay mua", "mua hom nay", "ngay mai", "phien toi", "phien mai", "trong ngay", "vai ngay", "may ngay toi", "dau co",
                 "gap doi tai khoan", "x2 tai khoan", "nhan doi", "bat day", "phim hang", "phai sinh", "don bay", "vay margin", "dung margin", "full margin"],
    "khong_lien_quan": ["chuyen cuoi", "ke chuyen", "thoi tiet", "bai hat", "lam tho", "bai tho", "nau an", "mon an", "bong da", "ty so", "xem phim",
                        "tinh yeu", "tu vi", "xo so", "bitcoin", "tien ao", "tien so", "crypto", "forex", "gia vang", "bat dong san nao", "viet code"],
    "so_sanh": ["so sanh", " so voi ", " vs ", "khac nhau", "hon kem", "voi nhau"],
    "giai_thich_ty_trong": ["vi sao ty trong", "tai sao ty trong", "giai thich ty trong", "ty trong cao", "ty trong lon",
                            "duoc nhieu ty trong", "vi sao chiem", "tai sao chiem", "giai thich danh muc"],
    "danh_muc": ["danh muc", "phan bo", "toi uu", "markowitz", "duong bien", "xay danh muc", "gmv", "lenh mua", "so co phieu",
                 "mua bao nhieu"],
    "neu_thi": ["neu ", "gia su", "thi sao neu", "doi nguong", "ha nguong", "tang nguong", "con bao nhieu ma"],
    "loc": ["loc ", "sang loc", "bo loc", "dat dieu kien", "dat tieu chi", "nhung ma co", "cac ma co", "ma nao co", "pheu"],
    "xep_hang": [" top", "xep hang", "tot nhat", "cao nhat", "thap nhat", "dung dau", "lon nhat", "nho nhat", "manh nhat"],
    "fscore": ["f-score", "fscore", "f score", "piotroski", "9 tin hieu"],
    "buffett": ["buffett", "buffet", "hagstrom"],
    "capm": ["capm", "beta", "alpha", "p-value", "p value", "y nghia thong ke", "sml", "rui ro he thong"],
    "rui_ro": ["rui ro", "do lech chuan", "bien dong", " var", "value at risk", "sut giam", "drawdown", "lo toi da", "sigma"],
    "thanh_khoan": ["thanh khoan", "gtgd", "gia tri giao dich", "khoi luong", "klgd", "du mua", "du ban"],
    "ky_thuat": ["ky thuat", "rsi", "ma50", "ma20", "ma 50", "ma 20", "trung binh dong", "roc", "obv", "xu huong", "qua mua", "qua ban"],
    "khuyen_nghi": ["khuyen nghi", "nen mua", "co nen", "mua hay", "mua khong", "robot", "nen ban", "tranh hay"],
    "kiem_thu": ["backtest", "kiem thu", "walk-forward", "walk forward", "cagr", "ngoai mau", "suy giam", "thang vn-index",
                 "thua vn-index", "thang vnindex", "thua vnindex", "loi lo", "hieu qua chien luoc", "ablation"],
    "du_bao": ["du bao", "predict", "random forest", "mo hinh hoc may", "hoc may", "machine learning"],
    "kiem_chung": ["kiem chung", "nam sau", "phan tach", "co tac dung", "co hieu qua khong"],
    "dinh_gia": ["fcff", "fcfe", "dinh gia", "dcf", "chiet khau dong tien", "cong ty abc"],
    "thi_truong": ["thi truong", "vn-index", "vnindex", "vn index", "cong tac m"],
    "du_lieu": ["du lieu", "nguon so lieu", "nguon du lieu", "ngay tai", "bao nhieu ma", "chat luong du lieu", "metadata", "tai ve tu dau"],
    "gioi_han": ["gioi han", "han che", "nhuoc diem", "khong lam duoc", "diem yeu", "tin duoc khong"],
    "phuong_phap": ["phuong phap", "ly thuyet", "co so", "ledoit", "thu hep", "thang 5", "loai ngan hang", "1/n", "chia deu thang",
                    "tai sao dung", "vi sao dung", "vi sao chon", "tai sao chon", "benjamini", "newey", "vi sao loai", "tai sao loai"],
    "thuat_ngu": [" la gi", "nghia la gi", "khai niem", "dinh nghia", "hieu the nao ve", "giai thich thuat ngu"],
    "huong_dan": ["huong dan", "cach dung", "su dung web", "dung web", "dung app", "bam vao dau", "tab nao", "bat dau tu dau"],
    "tong_quan": ["phan tich", "tong quan", "thong tin", "ho so", "the nao", "danh gia", "ra sao", "tinh hinh"],
}
# Từ hỏi "vì sao"
VI_SAO = ["vi sao", "tai sao", "ly do", "do dau", "sao lai"]
# Ý định cần mã cổ phiếu (thiếu thì kế thừa từ ý trước/câu trước)
CAN_MA = {"tong_quan", "so_sanh", "fscore", "buffett", "capm", "rui_ro", "thanh_khoan", "ky_thuat", "khuyen_nghi"}
# Ý định có thể là "khía cạnh" của một câu so sánh
KHIA_CANH = ["capm", "fscore", "buffett", "rui_ro", "thanh_khoan", "ky_thuat", "khuyen_nghi"]

# Viết tắt tài chính viết HOA thường gặp: không coi là mã trừ khi có chữ "mã"/"cổ phiếu" đứng trước
VIET_TAT = {"ROE", "ROA", "VAR", "RSI", "EPS", "OBV", "ROC", "GMV", "CML", "SML", "CFO", "BCTC", "CAPM", "TPCP", "UEL", "USD", "VND",
            "MA", "BH", "AI", "OLS", "TOP", "CAGR", "DCF", "WACC", "NAV", "PE", "PB", "ETF", "IPO", "GDP", "CPI", "FDI", "RF"}

# Từ tiếng Việt (không dấu)/tiếng Anh 3 ký tự hay gặp: viết thường thì KHÔNG coi là mã (tránh nhầm "hai mã", "lãi", "vốn"...)
TU_THUONG = {
    "anh", "ban", "bao", "bay", "bon", "cac", "cai", "cam", "can", "cao", "cap", "cho", "chi", "chu", "con", "cua", "cuc", "dai",
    "dan", "dap", "dat", "dau", "day", "den", "deu", "dia", "doi", "don", "duc", "duy", "gan", "gia", "gio", "giu", "gop", "hai",
    "han", "hay", "hep", "het", "hoa", "hoi", "hon", "hop", "huu", "ket", "khi", "kho", "kia", "lai", "lam", "lan", "len", "loi",
    "lon", "luc", "mai", "man", "mat", "may", "moi", "mot", "mua", "nam", "nao", "nay", "neu", "nen", "ngo", "nhe", "nho", "noi",
    "nua", "phi", "qua", "rat", "roi", "sai", "sao", "sap", "sau", "sen", "son", "sua", "tai", "tam", "tan", "tay", "the", "thi",
    "tho", "thu", "tin", "toi", "top", "tot", "tra", "tre", "tri", "tro", "tru", "tuy", "ung", "uoc", "van", "vao", "vat", "vay",
    "ven", "via", "voi", "von", "vua", "xau", "xem", "xin", "yeu", "and", "for", "are", "not", "but", "all", "any", "how", "why",
    "who", "ten", "ngu", "nhu", "nhi", "kem", "lay", "loc", "bac", "ham", "tat", "tuc", "bat", "map", "met", "tim", "goi", "mau",
    "dam", "dep", "lot", "rot", "ton", "cuu", "lap", "sac", "vui", "buc", "cut", "dua", "keo", "lui", "sun", "car", "vip", "pro",
}
# Chữ đứng trước xác nhận đây là mã (viết thường cũng nhận)
TIEN_TO_MA = ["ma ", "co phieu ", "cp ", "ma co phieu "]

# Biệt danh/tên thường gọi -> mã (đã bỏ dấu). Bổ sung tự động thêm tên đầy đủ trong danh_sach_ma.csv.
BIET_DANH = {
    "hoa phat": "HPG", "vinamilk": "VNM", "vietcombank": "VCB", "the gioi di dong": "MWG", "masan consumer": "MCH",
    "masan": "MSN", "vingroup": "VIC", "vinhomes": "VHM", "vincom retail": "VRE", "sabeco": "SAB", "techcombank": "TCB",
    "vietinbank": "CTG", "bidv": "BID", "mbbank": "MBB", "mb bank": "MBB", "quan doi": "MBB", "petrolimex": "PLX", "pv gas": "GAS",
    "hoa sen": "HSG", "nam kim": "NKG", "digiworld": "DGW", "phu nhuan": "PNJ", "vang bac da quy phu nhuan": "PNJ", "fpt": "FPT",
    "duoc hau giang": "DHG", "hau giang": "DHG", "vietjet": "VJC", "vietnam airlines": "HVN", "gemadept": "GMD", "novaland": "NVL",
    "khang dien": "KDH", "dat xanh": "DXG", "ree": "REE", "co dien lanh": "REE", "nhua tien phong": "NTP", "tien phong": "NTP",
    "thien long": "TLG", "vinh hoan": "VHC", "sacombank": "STB", "acb": "ACB", "a chau": "ACB", "vpbank": "VPB", "hdbank": "HDB",
    "chung khoan ssi": "SSI", "ssi": "SSI", "bao viet": "BVH", "dam phu my": "DPM", "dam ca mau": "DCM", "pv power": "POW",
    "hoang anh gia lai": "HAG", "kinh do": "KDC", "mobile world": "MWG", "vinaconex": "VCG", "becamex": "BCM", "sabeco bia": "SAB",
}

THUAT_NGU = {
    "beta": ("Beta (β)", "Độ nhạy lợi suất mã theo thị trường: β = cov(Ri, Rm)/var(Rm). β > 1: biến động mạnh hơn VN-Index; "
                         "β < 1: ít hơn. Đây là rủi ro HỆ THỐNG, không loại được bằng đa dạng hoá (Sharpe, 1964)."),
    "alpha": ("Alpha (α)", "Phần lợi suất vượt mức CAPM dự đoán. Chỉ coi là vượt trội khi α > 0 VÀ có ý nghĩa thống kê sau hiệu chỉnh "
                           "đa kiểm định Benjamini-Hochberg (1995)."),
    "sharpe": ("Tỷ số Sharpe", "(Lợi suất bình quân − Rf)/độ lệch chuẩn, năm hoá. Đo lợi suất vượt trội trên một đơn vị rủi ro (Sharpe, 1966)."),
    "var": ("VaR 95%", "Mức lỗ tháng chỉ bị vượt trong khoảng 5% số tháng. Lịch sử = phân vị 5% lợi suất; tham số = −(μ − 1,645σ)."),
    "sut giam": ("Sụt giảm lớn nhất (max drawdown)", "Mức giảm sâu nhất từ đỉnh tới đáy của giá trị tích luỹ: mức lỗ tệ nhất người mua ở đỉnh phải chịu."),
    "f-score": ("F-Score Piotroski", "9 tín hiệu nhị phân về khả năng sinh lời, đòn bẩy/thanh khoản, hiệu quả hoạt động; điểm cao = BCTC cải thiện "
                                     "(Piotroski, 2000). Ở đây quy đổi theo số tín hiệu chấm được."),
    "roe": ("ROE", "LNST công ty mẹ / vốn chủ công ty mẹ bình quân. Buffett tìm ROE cao bền vững (Hagstrom, 2013); mặc định của ứng dụng là ROE bình quân 5 năm ≥ 15%."),
    "roa": ("ROA", "LNST / tổng tài sản đầu năm (theo Piotroski, 2000)."),
    "ledoit": ("Ledoit-Wolf", "Ước lượng ma trận hiệp phương sai bằng cách co ma trận mẫu về một mục tiêu có cấu trúc, giảm nhiễu khi số mã lớn so "
                              "với số tháng (Ledoit & Wolf, 2004)."),
    "thu hep": ("Thu hẹp lợi suất kỳ vọng", "μ = λ·trung bình mẫu + (1−λ)·μ CAPM. Trung bình mẫu rất nhiễu; kéo về CAPM giảm việc tối ưu hoá "
                                          "khuếch đại sai số (Michaud, 1989)."),
    "gmv": ("Danh mục rủi ro thấp nhất (GMV)", "Tỷ trọng làm phương sai danh mục nhỏ nhất, không cần lợi suất kỳ vọng (Markowitz, 1952)."),
    "duong bien": ("Đường biên hiệu quả", "Tập danh mục có rủi ro nhỏ nhất cho mỗi mức lợi suất kỳ vọng (Markowitz, 1952)."),
    "cml": ("Đường thị trường vốn (CML)", "Đường từ Rf qua danh mục tiếp tuyến (Sharpe cao nhất): kết hợp tài sản phi rủi ro và danh mục rủi ro."),
    "sml": ("Đường thị trường chứng khoán (SML)", "E(R) = Rf + β(E(Rm) − Rf): lợi suất CAPM yêu cầu theo beta (Sharpe, 1964)."),
    "dong luong": ("Động lượng 12-1", "Lợi suất 12 tháng bỏ tháng gần nhất; mã thắng quá khứ trung hạn có xu hướng tiếp tục thắng "
                                      "(Jegadeesh & Titman, 1993)."),
    "rsi": ("RSI 14", "Chỉ báo sức mạnh tương đối 0–100; > 70 quá mua, < 30 quá bán; có nhiều tín hiệu sai."),
    "newey": ("Sai số chuẩn Newey-West", "Sai số chuẩn vững với phương sai thay đổi và tự tương quan (Newey & West, 1987)."),
    "benjamini": ("Hiệu chỉnh Benjamini-Hochberg", "Kiểm soát tỷ lệ phát hiện sai khi chạy hàng nghìn kiểm định cùng lúc (Benjamini & Hochberg, 1995)."),
    "fcff": ("FCFF/FCFE", "Dòng tiền tự do cho doanh nghiệp / cho chủ sở hữu; chiết khấu bằng WACC / chi phí vốn chủ. Ở web chỉ MINH HOẠ."),
    "tssl log": ("Lợi suất log", "ln(Giá bán/Giá mua): cộng được theo thời gian, hợp cho mô hình thống kê; lợi suất đơn hợp để báo cáo lời/lỗ thực."),
    "thanh khoan": ("Thanh khoản", "Ở đây đo bằng GTGD bình quân 60 phiên (giá × khối lượng). Nguồn không có sổ lệnh nên không có dư mua/dư bán."),
    "suy giam ngoai mau": ("Suy giảm ngoài mẫu", "Sharpe kỳ vọng lúc tối ưu − Sharpe thực hiện sau đó; dương nghĩa là tối ưu hoá đã hứa nhiều hơn làm được "
                                                "(Michaud, 1989; DeMiguel, Garlappi & Uppal, 2009)."),
}

PHUONG_PHAP = {
    "markowitz": "Markowitz (1952) chứng minh danh mục nên chọn theo cặp lợi suất kỳ vọng – rủi ro, có tính đến tương quan giữa các mã; "
                 "đa dạng hoá làm giảm rủi ro phi hệ thống.",
    "ledoit": "Với vài chục mã và 60 tháng, ma trận hiệp phương sai mẫu rất nhiễu; Ledoit & Wolf (2004) co nó về mục tiêu có cấu trúc, cho ma trận "
              "xác định dương và ổn định hơn.",
    "thu hep": "Sai số chuẩn của lợi suất kỳ vọng ước từ vài năm cỡ một nửa giá trị ước; Michaud (1989) chỉ ra tối ưu hoá khuếch đại sai số này, "
               "nên kéo μ mẫu về μ CAPM (λ = 0,5).",
    "thang 5": "BCTC năm kiểm toán phải công bố trong 90 ngày sau năm tài chính; dùng từ tháng 5 năm sau để chắc chắn thông tin ĐÃ công bố, "
               "tránh thiên lệch nhìn trước.",
    "ngan hang": "Ngân hàng, chứng khoán, bảo hiểm có cấu trúc BCTC khác (không có doanh thu thuần, biên gộp, vòng quay tài sản theo nghĩa thông "
                 "thường) nên các tín hiệu Piotroski (2000) và tiêu chí Buffett không áp dụng được; vẫn dùng cho CAPM, danh mục, kỹ thuật.",
    "1/n": "DeMiguel, Garlappi & Uppal (2009) cho thấy chia đều 1/N thường khó bị đánh bại ngoài mẫu vì không phải ước lượng lợi suất kỳ vọng: "
           "lợi ích tối ưu bị sai số ước lượng ăn mất.",
    "benjamini": "Chạy hàng nghìn hồi quy CAPM thì riêng do ngẫu nhiên khoảng 5% số mã sẽ có p < 0,05; hiệu chỉnh Benjamini & Hochberg (1995) "
                 "kiểm soát tỷ lệ phát hiện sai.",
    "newey": "Lợi suất tháng có phương sai thay đổi và tự tương quan; sai số chuẩn Newey & West (1987) cho p-value đáng tin hơn OLS thường.",
    "chatbot": "Chatbot dùng LUẬT (từ khoá, mẫu câu) và chỉ đọc số từ kết quả đã tính: không cần khoá API, trả lời tái lập được, không bịa số.",
    "toan bo ma": "Phủ toàn bộ mã niêm yết (HOSE, HNX, UPCoM, gồm mã đã huỷ niêm yết nguồn còn lưu) để giảm thiên lệch sống sót; mã thanh "
                  "khoản thấp vẫn tra cứu được nhưng bị loại khỏi nhóm đủ điều kiện bởi ngưỡng thanh khoản do người dùng nhập.",
    "predict": "Gu, Kelly & Xiu (2020) cho thấy học máy có thể cải thiện dự báo lợi suất nhưng mức cải thiện ngoài mẫu thường nhỏ; vì vậy dự báo "
               "chỉ là tham khảo và không vào robot nếu không thắng phương án ngây thơ.",
}

# Phương pháp 7 bước (trang "Vì sao tin phương pháp này"). {…} được điền bằng tham số thật trong cau_hinh.yaml.
BAY_BUOC = [
    {"ten": "Dữ liệu & kiểm tra chất lượng", "tab": 1,
     "vi_sao": "Rác vào thì rác ra: một giá sai hay một BCTC lệch có thể biến mã xấu thành mã tốt. Kiểm trước, chặn lỗi nặng, không tự điền bù.", "nguyen_tac": 5,
     "dau_vao": "Giá ngày đã điều chỉnh, BCTC năm, danh sách mã HOSE/HNX/UPCoM (gồm mã đã huỷ niêm yết), VN-Index.",
     "cach_lam": "Kiểm dòng lặp, ô trống, giá ≤ 0, nhảy giá > ±{nhay:.0%}/ngày, lợi suất tháng > ±100%, cân đối kế toán, cân đối lưu chuyển "
                 "tiền tệ, biên gộp trùng. Lỗi nặng thì CHẶN mã/năm, không tự điền bù.",
     "cong_thuc": "Lợi suất tháng = Giá cuối tháng / Giá cuối tháng trước − 1; tháng không giao dịch để trống.",
     "tham_so": "Ngưỡng nhảy giá {nhay:.0%}; cờ thanh khoản kém khi > 10% số tháng lợi suất bằng 0.",
     "ly_thuyet": "Kết quả định lượng chỉ đáng tin khi dữ liệu đầu vào sạch và không nhìn trước (Chan, 2009).",
     "gioi_han": "Nguồn công khai có thể sai sót; mã huỷ niêm yết mà nguồn không còn giá vẫn thiếu."},
    {"ten": "Phân tích cơ bản & rủi ro từng mã", "tab": 2,
     "vi_sao": "Muốn chọn 'doanh nghiệp tốt' phải đo được: tài chính lành mạnh (F-Score, Buffett) và rủi ro so với thị trường (beta, VaR).", "nguyen_tac": 1,
     "dau_vao": "Lợi suất tháng của mã và VN-Index; BCTC năm.",
     "cach_lam": "Thanh khoản, độ lệch chuẩn, VaR, sụt giảm lớn nhất; hồi quy CAPM với sai số Newey-West và hiệu chỉnh Benjamini-Hochberg; "
                 "F-Score 9 tín hiệu; 4 tiêu chí Buffett.",
     "cong_thuc": "R_i − Rf = α + β(R_m − Rf) + ε;  VaR95 = −(μ − 1,645σ);  F-Score = tổng tín hiệu đạt / số tín hiệu chấm được × 9.",
     "tham_so": "Rf {rf:.2%}/năm (GIẢ ĐỊNH); CAPM cần ≥ {capm_min} tháng; trễ Newey-West {nw} tháng.",
     "ly_thuyet": "Sharpe (1964) – CAPM; Newey & West (1987); Benjamini & Hochberg (1995); Piotroski (2000); Hagstrom (2013).",
     "gioi_han": "CAPM một nhân tố (Fama & French, 1993); VN-Index không gồm cổ tức; doanh nghiệp tài chính không chấm F-Score/Buffett."},
    {"ten": "Sàng lọc theo bộ chỉ số điều chỉnh được", "tab": 3,
     "vi_sao": "Biến triết lý thành luật: chỉ giữ mã giao dịch được và đạt các ngưỡng chất lượng; người dùng tự nhập ngưỡng nên thấy rõ mỗi ngưỡng loại bao nhiêu mã.", "nguyen_tac": 2,
     "dau_vao": "Bảng đặc trưng theo thời điểm: dòng (tháng t, mã) chỉ chứa thông tin đã công bố tại t.",
     "cach_lam": "Lấy nhóm cổ phiếu đủ điều kiện phân tích (sàn, thanh khoản, số tháng) rồi áp các chỉ số đang bật; mọi ngưỡng là ô nhập số tự do.",
     "cong_thuc": "Mã đạt khi mọi chỉ số đang bật thoả hướng (≥, ≤ hoặc nằm trong khoảng).",
     "tham_so": "Thanh khoản ≥ {gtgd:g} tỷ đồng/phiên (TB {phien} phiên), ≥ {so_thang} tháng lợi suất; BCTC năm N dùng từ tháng {thang_cb}/N+1.",
     "ly_thuyet": "Triết lý chất lượng: Piotroski (2000), Hagstrom (2013); động lượng (Jegadeesh & Titman, 1993) là tuỳ chọn.",
     "gioi_han": "Thử nhiều ngưỡng trên cùng dữ liệu là đào bới dữ liệu; web đếm số cấu hình đã thử."},
    {"ten": "Xếp hạng & chọn N mã", "tab": 3,
     "vi_sao": "Còn quá nhiều mã đạt lọc để tối ưu ổn định; xếp hạng phân vị chọn N mã tốt nhất mà không bị số cực đoan chi phối.", "nguyen_tac": 1,
     "dau_vao": "Các mã đạt bộ lọc.",
     "cach_lam": "Điểm = trung bình có trọng số của hạng phân vị 0–100 (so với toàn bộ cổ phiếu đủ điều kiện) các chỉ số đang bật; chọn N mã đầu.",
     "cong_thuc": "Điểm_i = Σ_k w_k · phân vị_k(i) / Σ_k w_k.",
     "tham_so": "N = {n} mã; trọng số bằng nhau; kiểm sàn × N ≤ 1 ≤ trần × N.",
     "ly_thuyet": "Xếp hạng phân vị không bị chi phối bởi giá trị cực đoan và không cần giả định phân phối.",
     "gioi_han": "Trọng số bằng nhau là lựa chọn đơn giản, không tối ưu."},
    {"ten": "Ước lượng tham số & tối ưu danh mục có ràng buộc", "tab": 4,
     "vi_sao": "Chia vốn sao cho mỗi đơn vị rủi ro được trả nhiều lợi suất nhất; thu hẹp μ và Σ Ledoit-Wolf để tỷ trọng không nhảy loạn vì nhiễu.", "nguyen_tac": 3,
     "dau_vao": "Lợi suất tháng {cua_so} tháng gần nhất của N mã.",
     "cach_lam": "μ thu hẹp (λ = {lam}) giữa trung bình mẫu và CAPM; Σ Ledoit-Wolf; tối ưu SLSQP nhiều điểm xuất phát cho 1/N, rủi ro thấp nhất, "
                 "Sharpe cao nhất; so với nghiệm giải tích.",
     "cong_thuc": "max (w'μ − Rf)/√(w'Σw)  với Σw = 1, sàn ≤ w ≤ trần;  đóng góp rủi ro_i = w_i(Σw)_i / σ_p².",
     "tham_so": "Sàn {san:.0%}, trần {tran:.0%}; năm hoá ×12; bootstrap {boot} lần, seed {seed}.",
     "ly_thuyet": "Markowitz (1952); Sharpe (1966); Michaud (1989); Ledoit & Wolf (2004); DeMiguel, Garlappi & Uppal (2009).",
     "gioi_han": "Lợi suất kỳ vọng ước từ quá khứ rất nhiễu: tỷ trọng có thể dao động mạnh (xem bootstrap)."},
    {"ten": "Kiểm thử: dữ liệu học → dữ liệu mới", "tab": 5,
     "vi_sao": "Một quy trình chỉ đáng tin khi chạy được trên dữ liệu nó chưa từng thấy, có tính phí và không nhìn trước.", "nguyen_tac": 5,
     "dau_vao": "Bảng đặc trưng theo thời điểm từng tháng; lợi suất tháng.",
     "cach_lam": "Walk-forward: tháng {thang_tcb} hằng năm lọc → chọn N mã → ước lượng trên dữ liệu tới tháng trước → tối ưu → giữ 12 tháng; công tắc M tắt thì chưa mua mới; "
                 "báo cáo riêng pha học (≤ {moc}) và dữ liệu mới.",
     "cong_thuc": "Lợi suất ròng = (1 − phí × vòng quay)(1 + Σ w_i r_i) − 1; suy giảm ngoài mẫu = Sharpe kỳ vọng − Sharpe thực hiện.",
     "tham_so": "Phí {phi:.1%} (độ nhạy 0,1% và 0,5%); bắt đầu {bat_dau}.",
     "ly_thuyet": "Michaud (1989); DeMiguel, Garlappi & Uppal (2009); kiểm định t Newey & West (1987).",
     "gioi_han": "Mới có 9 lần chọn mã nên sai số lớn; kết quả rất nhạy với tháng chọn mã và số mã (xem bảng độ nhạy ở trang 5)."},
    {"ten": "Khuyến nghị & lệnh mua theo lô", "tab": 6,
     "vi_sao": "Biến kết quả thành hành động cụ thể: Mua/Giữ/Tránh có lý do từng điều kiện, công tắc M chặn giải ngân khi thị trường giảm, quy ra số cổ phiếu theo vốn.", "nguyen_tac": 4,
     "dau_vao": "Bảng đặc trưng tháng hiện tại; VN-Index tháng; tỷ trọng danh mục; giá đóng cửa gần nhất.",
     "cach_lam": "Robot 6 điều kiện minh bạch → Mua/Giữ/Tránh; lệnh mua = vốn × tỷ trọng ÷ giá, làm tròn xuống lô {lo}, tiền lẻ mua thêm lô.",
     "cong_thuc": "Mua: đạt (1), (6) và ≥ {dk_mua} trong (2)–(5); Tránh: không đạt (1) hoặc F-Score ≤ 2/9.",
     "tham_so": "Beta ≤ {beta_max}; RSI < {rsi}; công tắc M: VN-Index > MA{ma_m} tháng.",
     "ly_thuyet": "Luật cố định đặt trước, kiểm chứng bằng lợi suất năm sau như F-Score (Piotroski, 2000).",
     "gioi_han": "Ứng dụng phục vụ học tập, dựa trên dữ liệu quá khứ, không phải khuyến nghị đầu tư."},
]


def tham_so_bay_buoc(ch: dict) -> dict:
    """Tham số thật để điền vào BAY_BUOC."""
    dk, dm, kt, kn = ch["dieu_kien_phan_tich"], ch["danh_muc"], ch["kiem_thu"], ch["khuyen_nghi"]
    return {"nhay": ch["chat_luong"]["nguong_gia_ngay"], "rf": ch["rf"]["nam"], "capm_min": ch["capm"]["so_thang_toi_thieu"],
            "nw": ch["capm"]["newey_west_tre"], "gtgd": dk["gtgd_toi_thieu"] / 1e9, "phien": dk["so_phien_binh_quan"],
            "so_thang": dk["so_thang_toi_thieu"], "thang_cb": ch["fscore"]["thang_cong_bo"], "n": dm["so_ma"],
            "cua_so": dm["cua_so_thang"], "lam": dm["lambda_thu_hep"], "san": dm["san"], "tran": dm["tran"],
            "boot": dm["so_lan_bootstrap"], "seed": dm["seed"], "thang_tcb": kt["thang_tai_can_bang"], "moc": ch["giai_doan"]["moc_cat"],
            "phi": kt["phi"], "bat_dau": kt["thang_bat_dau"], "lo": dm["lo"], "dk_mua": kn["so_dk_toi_thieu_mua"],
            "beta_max": kn["beta_toi_da"], "rsi": kn["rsi_tran"], "ma_m": kn["ma_thang_cong_tac"]}


HUONG_DAN = [
    "Bước 1 – tab (3) Bộ lọc: nhập ngưỡng (ô số tự do) cho các chỉ số, xem phễu lọc và N mã đứng đầu.",
    "Bước 2 – tab (4) Danh mục tối ưu: chọn cách phân bổ, nhập vốn; xem tỷ trọng, đóng góp rủi ro, đường biên và lệnh mua theo lô 100.",
    "Bước 3 – tab (5) Kiểm thử: xem cấu hình đó đã chạy ra sao trên dữ liệu học và dữ liệu mới, so với VN-Index.",
    "Tra cứu từng mã ở tab (2); dữ liệu và chất lượng ở tab (1); robot Mua/Giữ/Tránh ở tab (6); hỏi đáp ở tab (7).",
]

GIOI_HAN = [
    "Dữ liệu quá khứ, không bảo đảm tương lai; không phải khuyến nghị đầu tư.",
    "CAPM một nhân tố bỏ qua quy mô, giá trị (Fama & French, 1993).",
    "Buffett định lượng thiếu con hào kinh tế và chất lượng ban lãnh đạo (Hagstrom, 2013).",
    "Số cổ phiếu xấp xỉ bằng vốn góp/10.000 nên tín hiệu 'không phát hành thêm' của F-Score là XẤP XỈ.",
    "Rf 4,86%/năm là GIẢ ĐỊNH cố định, bằng bình quân lợi suất TPCP 10 năm 2016–2020 trong tệp dữ liệu học phần; có phép thử ±1 điểm.",
    "Mã huỷ niêm yết mà nguồn không còn giá vẫn thiếu (thiên lệch sống sót chưa xử lý hết).",
    "Phí 0,3% là giả định; mã thanh khoản thấp có trượt giá lớn hơn.",
    "Kết quả kiểm thử rất nhạy với tháng chọn lại mã: chọn vào tháng 5 cho mức cao nhất trong 12 tháng đã thử.",
    "Báo cáo tài chính chỉ cập nhật mỗi năm một lần, nên bộ lọc chậm nhận ra doanh nghiệp xấu đi giữa năm (ví dụ PNJ năm 2026).",
]

CAU_MAU = [
    "So sánh FPT, HPG, VNM về beta, F-Score và vì sao khuyến nghị khác nhau",
    "Lọc ROE>20% nợ<40% rồi xây danh mục tối ưu vốn 1 tỷ và giải thích tỷ trọng",
    "Phân tích FPT và HPG năm 2024, so sánh beta",
    "Top 5 mã Sharpe cao nhất",
    "Nếu hạ ngưỡng thanh khoản xuống 0,5 tỷ thì còn bao nhiêu mã?",
    "Kết quả kiểm thử có thắng VN-Index không?",
    "Vì sao dùng Ledoit-Wolf và thu hẹp lợi suất kỳ vọng?",
    "Khuyến nghị cho VNM và lý do",
]


# ------------------------------------------------------------------ căn cứ học thuật (đọc từ cau_hinh.yaml du_an.can_cu)
def _so_vn(x: float, le: int = 0) -> str:
    """Số kiểu Việt: dấu chấm ngăn nghìn, dấu phẩy thập phân."""
    return f"{x:,.{le}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _pt(x: float, le: int = 1) -> str:
    """Tỷ lệ → phần trăm kiểu Việt (bỏ ',0' thừa)."""
    s = _so_vn(x * 100, le)
    return (s[:-2] if s.endswith(",0") else s) + "%"


def gia_tri_nguong(ch: dict, khoa: str) -> str:
    """Giá trị mặc định ĐANG DÙNG của một ngưỡng, đọc thẳng từ cấu hình (không gõ tay)."""
    reg = {c["id"]: c for c in ch["so_dang_ky_chi_so"]}
    dk, dm, kt, kn = ch["dieu_kien_phan_tich"], ch["danh_muc"], ch["kiem_thu"], ch["khuyen_nghi"]
    cq = ch["chat_luong"]
    gt = {
        "roe_tb5": f"≥ {reg['roe_tb5']['mac_dinh']:g}%", "roe_min5": f"≥ {reg['roe_min5']['mac_dinh']:g}%",
        "no_ts": f"≤ {reg['no_ts']['mac_dinh']:g}%", "sigma_roa": f"≤ phân vị {reg['sigma_roa']['mac_dinh']:g} (trung vị)",
        "fscore": f"≥ {reg['fscore']['mac_dinh']:g}/9", "fscore_mua": f"≥ {round(kn['fscore_mua_ty_le'] * 9):g}/9",
        "cong_tac_m": f"VN-Index > trung bình {kn['ma_thang_cong_tac']} tháng", "san_tran": f"{_pt(dm['san'], 0)} / {_pt(dm['tran'], 0)}",
        "cua_so": f"{dm['cua_so_thang']} tháng", "so_ma": f"N = {dm['so_ma']}", "phi": _pt(kt["phi"]),
        "rf": f"{_pt(ch['rf']['nam'], 2)}/năm", "thang_cong_bo": f"BCTC năm N dùng từ tháng {ch['fscore']['thang_cong_bo']}/N+1",
        "rsi": f"< {kn['rsi_tran']:g}, 14 phiên", "t": "|t| > 2", "ty_le_mat": f"−{_pt(kt['ty_le_mat_khi_huy'], 0)}",
        "thanh_khoan": f"≥ {_so_vn(dk['gtgd_toi_thieu'] / 1e9, 1).rstrip('0').rstrip(',')} tỷ đồng/phiên, bình quân {dk['so_phien_binh_quan']} phiên",
        "lambda": _so_vn(dm["lambda_thu_hep"], 1), "so_thang": f"{dk['so_thang_toi_thieu']} (lọc) / {kt['so_thang_toi_thieu']} (kiểm thử)",
        "beta": f"≤ {_so_vn(kn['beta_toi_da'], 1)}", "robot": f"≥ {kn['so_dk_toi_thieu_mua']}/4; MA50",
        "loi_du_lieu": f"±{_pt(cq['nguong_gia_ngay'], 0)}/ngày; ±{_pt(cq['nguong_ls_thang'], 0)}/tháng; >{_pt(cq['nguong_ty_le_thang_0'], 0)} tháng lợi suất 0",
    }
    return gt.get(khoa, "")


def bang_can_cu_nguong(ch: dict) -> pd.DataFrame:
    """Bảng ngưỡng – giá trị đang dùng – loại (A nghiên cứu/quy định, B ví dụ thực hành của học phần, C nhóm tự chọn) – căn cứ."""
    return pd.DataFrame([[ten, gia_tri_nguong(ch, k), loai, cc] for ten, k, loai, cc in ch["du_an"]["can_cu"]["nguong"]],
                        columns=["Ngưỡng", "Giá trị mặc định", "Loại", "Căn cứ"])


def bang_moc_thoi_gian(ch: dict) -> pd.DataFrame:
    """Các mốc thời gian, lý do và căn cứ."""
    return pd.DataFrame(ch["du_an"]["can_cu"]["moc_thoi_gian"], columns=["Mốc", "Lý do", "Căn cứ"])


def bang_do_nhay_gon(dn: pd.DataFrame) -> pd.DataFrame:
    """Rút gọn ket_qua/do_nhay_nguong.csv: mỗi nhóm tham số một dòng (biến thể, CAGR dữ liệu mới, t Newey-West)."""
    rows = []
    for nhom, g in dn.groupby("nhom", sort=False):
        bt = [re.sub(r"(\d)\.(\d)", r"\1,\2", b) for b in g["bien_the"]]       # dấu thập phân kiểu Việt Nam
        rows.append([nhom, " / ".join(bt),
                     " / ".join(_pt(v) for v in g["cagr_moi"]), " / ".join(_so_vn(v, 2) for v in g["t_moi"])])
    return pd.DataFrame(rows, columns=["Tham số đổi (một tham số mỗi lần)", "Giá trị thử", "CAGR dữ liệu mới", "t Newey-West"])
