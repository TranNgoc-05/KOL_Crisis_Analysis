# Phân tích sự kiện v2

Giải nén vào thư mục gốc KOL_Crisis_Analysis trên branch feat/event-level-analysis. V2 cập nhật mã và cấu hình cùng tên v1. Commit hoặc sao lưu thay đổi local trước khi thay thế. Đầu ra v2 dùng thư mục riêng. Không cần chạy lại GĐ6. Không đưa dữ liệu cá nhân, văn bản, ID hoặc từ khóa chưa duyệt lên GitHub công khai.

## Windows PowerShell, chạy từ gốc dự án

```powershell
python -m venv .venv-events
.\.venv-events\Scripts\python.exe -m pip install -r requirements-event.txt
.\.venv-events\Scripts\python.exe -m unittest discover -s tests -p test_aggregate_events.py
.\.venv-events\Scripts\python.exe -m src.features.aggregate_events keywords
```

Nếu đã cài v1, dùng môi trường hiện tại và chạy python -m src.features.aggregate_events keywords. Lệnh keywords chạy toàn bộ pipeline và yêu cầu văn bản. Lệnh all cho phép chạy thiếu văn bản khi chưa có đầu ra từ khóa cũ. Chỉ lấy kết quả sau khi lệnh thành công. Mỗi lần chạy cập nhật các file v2 cùng tên.

## Đầu vào

- data/features/comments_t0_t14_sentiment.csv bắt buộc cho bản dữ liệu 19.990 UID hiện tại. Đọc các ID dưới dạng chuỗi.
- Ưu tiên data/preprocessed/sc1_simple_clean_phobert_t0_t14.csv gồm sample_uid và text_phobert. Dự phòng data/annotated/comments_T0_T14_for_annotation.csv với comment_text_clean. Hai nguồn có thể khác nhau. Kiểm tra nguồn trong event_data_audit.json. Không dùng riêng file 9.442 mẫu hoặc CSV chẩn đoán để chạy chính thức.
- Đối chiếu ba UID với annotation nếu có. same_as_window chỉ cho biết khớp cửa sổ đã dùng để ghép. Cần rà soát lại thời gian, post_id, nội dung và ánh xạ sự kiện với bản thu thập gốc, nhất là CMT_12982. Chưa tự sửa metadata.
- Thay đường dẫn tại configs/event_analysis.yaml. CPU là đủ.

## Đầu ra

data/features/event_v2/ chứa event_features.csv (29 dòng) và event_daily_features.csv (435 dòng). ARI bằng 100 lần tỷ lệ tiêu cực. Ngày trống giữ 0 bình luận và không có ARI. Đếm người và bài riêng từng nhóm, không cộng số người duy nhất theo ngày để suy ra tổng kỳ.

reports/event_analysis_v2/ chứa báo cáo event_analysis_report.md, 6 ảnh PNG, event_data_audit.json, metadata_review.csv, event_source_distribution.csv, event_engagement.csv, event_statistical_tests.csv và event_sensitivity.csv. Giữ ảnh cùng thư mục báo cáo. Tương tác đo bằng lượng bình luận, người bình luận và phản hồi. Chưa có lượt thích hoặc lượt xem.

Mann–Whitney U hai phía dùng xấp xỉ chuẩn với hiệu chỉnh đồng hạng và liên tục. Mỗi sự kiện là một quan sát. r = 2U_Drama/(n_Drama × n_Positive) − 1. Kiểm định chính dùng ARI toàn bộ nhãn. Các phân tích phụ thăm dò chưa hiệu chỉnh đa kiểm định. Ba ngưỡng 50/100/200 lọc theo tổng bình luận mỗi sự kiện, độc lập với nhau. Điểm 0,5 chỉ dùng kiểm tra độ nhạy.

## Từ khóa

event_keywords.csv ghi support (số bình luận chứa cụm), mean_tfidf và ranking_score. TF-IDF trên toàn tập chỉ phục vụ mô tả. Tạo cụm 1–3 tiếng kề nhau trước khi lọc, không nối qua dấu câu. Loại từ đơn một ký tự, lọc từ dừng ở biên cụm, ưu tiên giữ phủ định. Loại cụm trùng một phần tên KOL và cụm con đã có trong danh sách. Bộ lọc tên có thể bỏ nhầm từ thông dụng và không nhận hết biệt danh. Chỉnh configs/event_stopwords.txt nếu cần, giữ nguyên SC1.

Mặc định cần ít nhất 3 bình luận trong tập và 2 trong nhóm. Xếp hạng bằng mean_tfidf × (1 + 0,35 × (số tiếng − 1)). Đây là lựa chọn thăm dò ưu tiên cụm từ. Tối đa 20 cụm mỗi nhóm, không ép đủ 1.080 dòng như v1. event_topics.csv có 58 dòng, mỗi sự kiện có all và negative. review cần đọc ngữ cảnh, no_comments là nhóm rỗng, insufficient_terms là chưa đủ cụm đạt chuẩn. Dùng 5 gợi ý đầu để đặt chủ đề sau khi kiểm tra thủ công, tránh suy diễn nguyên nhân từ từ khóa.

## Kiểm tra trước bàn giao

Đã chạy 8 kiểm thử, đối chiếu hai bảng đặc trưng và các kiểm định v1 trên 19.990 dòng. Thử riêng bộ trích xuất trên 1.047 dòng văn bản chẩn đoán, chưa kiểm tra chất lượng từ khóa toàn bộ 19.990 dòng. Tập chẩn đoán không đại diện cho toàn bộ dữ liệu.
