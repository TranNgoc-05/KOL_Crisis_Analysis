# T12 – Group-disjoint train/validation/test
Giải nén vào thư mục gốc KOL_Crisis_Analysis (không ghi đè requirements.txt).
Python 3.10+; chạy tại gốc:
    python -m pip install -r requirements-split.txt
    python -m unittest discover -s tests -p test_group_split.py -v
    python -m src.splitting.build_splits --config configs/split.json

Đầu vào: 2 CSV annotated và 6 CSV preprocessed theo configs/split.json.
Nếu dữ liệu đã chốt mang hậu tố 9442_1, sửa revision thành 9442_1; không trộn phiên bản.
Nếu schema khác, kiểm tra cột được báo thiếu; không tự sửa ID hoặc điền metadata suy đoán.
Giữ nguyên các ID dưới dạng chuỗi; không mở/lưu lại CSV bằng Excel.
Mọi file đầu vào phải cùng phiên bản, cùng 9442 UID/nhãn/nguồn nhãn.
Các lỗi định dạng hoặc khác metadata bị loại có ghi lý do; xem audit trước khi nghiệm thu.

Phương pháp:
- Dùng annotation làm nguồn metadata; lấy gold_round từ file nhãn.
- Nhóm liên thông event_id, tên KOL chuẩn hóa và post_id. Không tách nhóm.
- 3 UID mâu thuẫn đã ghi trong báo cáo bị cách ly. Nếu nhóm xác minh và sửa, tạo phiên bản mới.
- Loại mẫu rỗng hoặc #ERROR! ở bất kỳ nhánh nào để dùng cùng tập mẫu.
- Chống trùng văn bản chính xác sau NFKC, casefold, gộp whitespace: với mỗi trường
  (raw và 6 trường văn bản), giữ các lần xuất hiện ở một nhóm ưu tiên có nhiều mẫu human,
  sau đó số lượng và group_id; cách ly những nhóm khác. Có thể giảm dữ liệu đáng kể, nhất là
  các phản ứng ngắn, nên công bố số lượng và phân bố trước/sau; không khẳng định đã xử lý near-duplicate.
- Tìm 20.000 phân hoạch nhóm theo seed 42, tối ưu kích thước, phân bố lớp, nguồn human,
  loại sự kiện và tỷ lệ effective. Yêu cầu mỗi tập có cả ba lớp và cả hai loại sự kiện
  trước khi lọc nguồn nhãn, ít nhất 2 nhóm mỗi tập.
- Chỉ train có thể chứa nhãn LLM; validation/test dùng human. LLM ở nhóm holdout
  nằm trong manifest nhưng eligible=False. Gold không phải tập test riêng; có cờ is_gold.
- Đây là đánh giá khả năng tổng quát hóa trên KOL/sự kiện chưa thấy, không phải dự báo tương lai.
- Chỉ fit TF-IDF/tokenizer học từ corpus, scaler, resampling, class weights trên train;
  pretrained PhoBERT tokenizer cố định có thể dùng cho mọi tập. Tune và early stop trên validation;
  test chỉ dùng khi cấu hình đã khóa. Không đưa event/KOL/ID, label_source, gold_round vào features.
- Không dùng test để sửa dictionary/preprocessing hay chọn seed. Nếu từ điển/normalizer học
  trên corpus toàn bộ, phải fit lại bằng train; quy tắc cố định bên ngoài corpus thì được.
- Dùng group CV bên trong train nếu cần; luôn fit preprocessing trong từng fold.
- Tập dữ liệu cá nhân không đưa lên repo công khai.

Đầu ra data/splits/v1:
- split_manifest.csv (mỗi UID có split, eligible, reason, event_id, kol_key, group_id, label, source, is_gold)
- distribution.csv, group_summary.csv, audit.json (hash SHA256 input/manifest, seed, counts)
- 6 thư mục scenario_model, mỗi thư mục train.csv, validation.csv, test.csv có UID, text và label.
- Không ghi đè v1; thay output trong config thành v2 nếu thực sự cần tạo phiên bản mới.
- Tất cả model phải đọc cùng manifest và cùng tập UID eligible. Không dùng hàng eligible=False.
- Nếu tỷ lệ thực tế lệch mục tiêu, xem kích thước nhóm và số excluded; không chọn lại seed theo test score.

Kiểm thử: test tổng hợp xác minh tái lập, cách ly lỗi, nhóm disjoint, human-only holdout,
cùng UID ở cả 6 biến thể, và từ chối nhãn sai. Chưa chạy end-to-end trên toàn bộ CSV thật.
