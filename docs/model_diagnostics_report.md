# Báo cáo chẩn đoán mô hình và đánh giá độ vững trên Validation
## Hiệu năng và quyết định đề xuất
Trên 1.101 mẫu Validation do người gán nhãn, PhoBERT SC1 đạt Macro-F1 0,5492, SVM SC4 đạt 0,4924. Khoảng cách Train–Validation tương ứng 0,2602 và 0,3071 vẫn cao. SC1 đạt đỉnh Macro-F1 ở epoch 3 rồi giảm, trong khi Validation loss tăng. Giữ checkpoint epoch 3, ghi rõ hạn chế tổng quát hóa. Với LLM weight 1,0 so với Human-only, mức tăng Macro-F1 lần lượt là 0,0201 và 0,0095. Ablation PhoBERT chỉ chạy một seed.
## Độ vững
PhoBERT SC1 nhận diện đúng 3/27 mẫu tích cực trong Drama và 37/113 mẫu tiêu cực trong sự kiện Positive. Hiệu chỉnh xác suất tăng Macro-F1 lên 0,5540 nhưng tăng số dự đoán Neutral từ 586 lên 598 và giảm số Negative đúng từ 98 xuống 97. Đề xuất giữ argmax mặc định.
## Phân tích lỗi
Trong 150 mẫu phân tầng có ít nhất một mô hình sai, 68 mẫu cả hai sai, 46 mẫu chỉ SVM sai và 36 mẫu chỉ PhoBERT sai. Mã nguyên nhân gồm 40 cảm xúc hàm ẩn, 26 tiếng lóng hoặc lỗi chính tả, 23 nhiều đối tượng hoặc cảm xúc, 18 thiếu ngữ cảnh, 12 biến đổi tiền xử lý, 12 nhãn khó phân định, 11 mỉa mai, 6 emoji và 2 chưa rõ. Trong 12 mẫu biến đổi tiền xử lý có 11 mẫu chỉ SVM sai. Đây là giả thuyết định tính trong mẫu review, chưa tách riêng ảnh hưởng kiến trúc và tiền xử lý.
## Từ khóa
Trong 269 cặp từ khóa và bình luận thuộc 254 bình luận, nhóm đánh dấu 69 cặp nhắc KOL mục tiêu, 141 cặp nhắc người khác hoặc tag, 29 cặp nhắc nhân vật công chúng khác, 25 cặp từ thông dụng và 5 cặp chưa rõ. Các số liệu dựa trên mã hiện tại sau khi bỏ khoảng trắng. Train và Validation không trùng KOL key, group, event hoặc post ID. Loại sáu unigram nghi vấn làm Macro-F1 của SVM SC4 giảm từ 0,4924 xuống 0,4904. Chưa thấy lợi ích khi loại đồng loạt. Kết quả này không loại trừ mọi dạng phụ thuộc ngữ cảnh.

## Nguồn nhãn và quy tắc thống kê
Trong 2.037 mẫu LLM, 193 mẫu bị loại theo chính sách giữ riêng nhóm đánh giá, 34 mẫu trùng giữa nhóm và 11 mẫu bị lỗi hoặc rỗng. Train gồm 1.799 mẫu LLM và 4.706 mẫu Human. Thống kê dùng mã phân loại hợp lệ sau khi bỏ khoảng trắng hai đầu. Hai ghi chú lỗi và 50 ghi chú từ khóa bỏ trống vẫn được tính theo mã đã điền.

## Quyết định trước GĐ6
Đề xuất PhoBERT SC1 đơn làm mô hình chính, Linear SVM SC4 đối chứng, ensemble SC1 bổ sung. Ensemble sau hiệu chỉnh đạt 0,5512 so với 0,5457 ban đầu. Giữ argmax để so sánh nhất quán. Không loại sáu từ theo danh sách cố định. Hai mã target_kol ở CMT_17808 và CMT_17705 còn thiếu căn cứ về tên gọi khác của KOL. Giữ nguyên phân loại nhóm gửi. Kiểm tra trọng số, tokenizer và thứ tự lớp của checkpoint, ghi nhận cấu hình đã thống nhất trước khi chấm Test. Không dùng điểm Test để điều chỉnh mô hình.
