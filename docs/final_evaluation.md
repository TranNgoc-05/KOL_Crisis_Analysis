# IE403 · Khóa mô hình và đánh giá cuối cùng

Mã nguồn áp dụng cho nhánh feat/phase5-diagnostics-and-robustness tại commit 8be794644576a1194658278dd253bb55ec514089. Giải nén vào thư mục chứa src/, configs/ và models/. Không sửa cấu hình đã đề xuất. File model_freeze.json ghi trạng thái chính thức sau khi kiểm tra trên máy có đủ dữ liệu. Bộ mã này chưa chứa kết quả Test.

## 1. Chuẩn bị một bản làm việc duy nhất

Nếu đang ở nhánh GĐ5 có đủ file, chạy git status và git rev-parse HEAD. Nếu cần bản sạch, dùng lệnh dưới đây từ thư mục cha rồi giải nén ZIP vào thư mục mới.

```bash
git clone --branch feat/phase5-diagnostics-and-robustness --single-branch https://github.com/TranNgoc-05/KOL_Crisis_Analysis.git KOL_Crisis_Analysis_final
cd KOL_Crisis_Analysis_final
git switch -c feat/final-evaluation 8be794644576a1194658278dd253bb55ec514089
```

Dùng môi trường đã chạy GĐ4 và GĐ5. Nếu cần môi trường mới, khớp scikit-learn==1.10.0, joblib==1.6.0 và transformers==4.57.6 theo repository. Cần torch tương thích CUDA, numpy, pandas, matplotlib, seaborn và PyYAML. Không cài đè toàn bộ requirements.txt lên Colab đang chạy. Giữ quyền truy cập backbone vinai/phobert-base-v2 từ cache hoặc Hugging Face cho bước nạp checkpoint gốc. Chỉ dùng trọng số của nhóm từ nguồn tin cậy.

Giữ project trên ổ bền vững, ưu tiên Drive riêng khi chạy Colab. Không để mất thư mục reports/final_evaluation sau khi ngắt máy. Không chạy đồng thời ở nhiều máy. Các file cần có gồm

- data/splits/v1/audit.json và split_manifest.csv nguyên bản. Khi sao chép tránh đổi xuống dòng vì có kiểm tra SHA-256.
- Trong data/splits/v1/ có sáu thư mục sc1_simple_clean_svm, sc3_emoji_only_svm, sc4_emoji_visolex_svm, sc1_simple_clean_phobert, sc3_emoji_only_phobert, sc4_emoji_visolex_phobert. Mỗi thư mục chứa train.csv, validation.csv, test.csv. Chưa cần đọc test.csv để chạy check.
- data/preprocessed/ chứa sáu file cùng tên thư mục trên thêm _9442.csv hoặc _9442_1.csv. Mã ưu tiên _9442.csv theo diagnostic_data.py. Chỉ đặt bản thực sự dùng để chia v1 tại đó. Nếu có sai khác, tìm lại bản đầu vào v1 thay vì sửa split hoặc nới kiểm tra.
- models/baselines/ có dummy_majority.joblib, dummy_stratified.joblib, sc1_linear_svm_default.joblib. models/svm/ có sc1_svm_best.joblib, sc3_svm_best.joblib, sc4_svm_best.joblib. Dùng file nhị phân theo đúng commit. Không tự train lại khi khác phiên bản scikit-learn.
- models/phobert/sc1/best_single_seed/, models/phobert/sc3/best_single_seed/, models/phobert/sc4/best_single_seed/ và models/phobert/sc1/seed_42/, seed_100/, seed_2026/ (ba thư mục seed đều thuộc sc1). Mỗi thư mục cần model_state.pt, checkpoint_meta.json, tokenizer_config.json, vocab.txt, bpe.codes và các file tokenizer gốc. Không thay best_single_seed bằng seed_42 dù Macro-F1 bằng nhau.
- Các review CSV chỉ cần khi chạy lại summarize. Nếu thiếu, lấy riêng reports/robustness_analysis/ từ model_diagnostics_final.zip. Không chạy prepare để tạo lại review.

## 2. Kiểm tra và khóa trước Test

Chạy ở gốc project. Lệnh unittest chỉ sử dụng dữ liệu mô phỏng.

```bash
python -m unittest discover -s tests -p test_final_evaluation.py
python -m src.evaluation.final_evaluation check
python -m src.evaluation.final_evaluation freeze
python -m src.evaluation.final_evaluation verify
python -m src.evaluation.final_evaluation package
```

check có thể chạy CPU. Lệnh này đối chiếu manifest, nguồn nhãn, bốn khóa phân nhóm cho cả ba cặp tập, Train và Validation theo sample_uid. Nó đọc manifest và file tiền xử lý tổng nhưng chưa đọc test.csv hay tính điểm Test. Các checkpoint được đối chiếu với metadata và bảng thông số GitHub. File JSON kế hoạch lưu cả Git blob ID của sáu joblib. SHA-256 của trọng số .pt được lập tại máy chạy vì GitHub không cung cấp trọng số để so sánh.

freeze chạy lại Validation trên chính artifact sẽ sử dụng, gồm cả ba seed SC1. Sai lệch tuyệt đối từ 0,000051 trở lên sẽ dừng. Chỉ khóa sau khi đạt đủ điều kiện. Ghi lại mã SHA-256 in sau FROZEN, cất bản sao reports/final_evaluation/model_freeze.json trước khi chấm. Các trọng số nguồn nhãn 1,0 theo thiết kế huấn luyện, không phải thông tin suy ra từ tensor. Không đổi môi trường hay sửa file sau freeze. Nếu đã có khóa thì dùng verify.

package sao chép checkpoint chính, cấu hình encoder, tokenizer, khóa, mã dự đoán và SVM SC4 sang models/frozen_sc1/. Nạp lại offline trên Validation trước khi ghi package_checked.json. Nếu bước này bị gián đoạn, giữ bản dở ở tên khác và chạy lại package với khóa cũ. Dự đoán riêng trên dữ liệu SC1 mới sau đóng gói bằng lệnh dưới đây. CSV phải có sample_uid và text_phobert đã xử lý đúng SC1. Không dùng lệnh này để chấm Test.

```bash
python models/frozen_sc1/predict_frozen.py input_sc1.csv output_predictions.csv
```

## 3. Đánh giá một lần

Chỉ chạy sau khi xác nhận phạm vi cố định gồm ba baseline, sáu tổ hợp và ensemble SC1. Mô hình chính PhoBERT SC1 seed 42, epoch 3, pooling CLS, độ dài 128, dropout 0,2, weighted CE, argmax. SVM SC4 là đối chứng. Ensemble lấy trung bình xác suất ba seed 42, 100 và 2026. Không áp dụng threshold, không thêm masking hay gộp Validation vào Train. Không thay mô hình theo thứ hạng Test.

```bash
python -m src.evaluation.final_evaluation evaluate
```

Bước này đối chiếu sáu file Test với nguồn và manifest, kiểm tra 1.353 Human, xác nhận UID và nhãn giống nhau, rồi ghi test_run.json và cache. Nếu lỗi trước khi tạo test_run.json, khôi phục đúng file gốc và chạy evaluate. Nếu trạng thái running do mất kết nối, dùng lệnh resume bên dưới. Các mô hình đã lưu cache sẽ được bỏ qua. Mô hình đang dở có thể cần tính lại. Nếu complete, chỉ dùng report. Lệnh report không gọi model. Không xóa khóa hoặc cache để chạy lại. Cơ chế chặn dựa trên thư mục chung được giữ nguyên.

```bash
python -m src.evaluation.final_evaluation resume
python -m src.evaluation.final_evaluation report
```

Hai lệnh trên dùng riêng theo tình trạng. Đọc reports/final_evaluation/ theo thứ tự sau.

1. test_run.json và model_freeze.json xác nhận lượt chạy và mã băm.
2. test_summary.csv gồm 10 dòng, chênh lệch bằng Test trừ Validation. per_class.csv gồm 30 dòng. Các PNG chuẩn hóa theo hàng nhãn thật và *_counts.csv giữ số đếm.
3. ablation.csv ghi SC3 trừ SC1 và SC4 trừ SC3 cho từng họ. Các cấu hình có thể khác siêu tham số nên không suy diễn quan hệ nhân quả.
4. paired_bootstrap.csv dùng 1.000 lần lấy mẫu có hoàn lại theo group_id. Cặp chính định trước là PhoBERT SC1 và SVM SC4. Hai cặp theo thứ hạng chỉ thăm dò. final_report.md tóm tắt kết quả. predictions.csv và cache chứa dữ liệu cấp mẫu, giữ riêng tư.

## 4. Tạo dữ liệu sự kiện

Thay đường dẫn ví dụ bằng vị trí file thật. Chỉ thực hiện sau khi Test complete.

```bash
python -m src.evaluation.final_evaluation events --window data/processed/comments_T0_T14_for_annotation.csv
```

Mã thử chuẩn hóa NFC, URL và khoảng trắng trên comment_text_clean. Phải khớp tuyệt đối text_phobert của 9.442 UID tham chiếu trước khi dự đoán. Nếu sc1_mismatch.csv xuất hiện, lấy bản SC1 do pipeline gốc tạo cho đủ 19.990 UID, gồm sample_uid và text_phobert. Không lấy trực tiếp hàm process của clean_comments.py vì có thêm ViTokenizer. Dùng lệnh sau nếu cần bản SC1 được chuẩn bị riêng.

```bash
python -m src.evaluation.final_evaluation events --window data/processed/comments_T0_T14_for_annotation.csv --prepared data/preprocessed/sc1_simple_clean_phobert_t0_t14.csv
```

Kết quả data/features/comments_t0_t14_sentiment.csv giữ metadata từ cửa sổ gốc, 7.405 Human, 2.037 Gemini và thêm 10.548 dự đoán. Nhóm cuối bao gồm cả những UID từng bị loại khỏi tập nhãn đã duyệt, cần lưu ý khi phân tích. model_score là xác suất softmax lớn nhất, chưa hiệu chuẩn. Cột metadata_review đánh dấu CMT_12609, CMT_08551, CMT_12982 theo nghiệm thu. Cần xác minh trước khi kết luận về các sự kiện liên quan. Không sử dụng nhãn dự đoán để đánh giá độ chính xác.

## 5. Lưu mã

Chỉ đưa các file mã và tài liệu mới vào Git. Giữ riêng models/frozen_sc1/, reports/final_evaluation/, data/, các review và cache. Không dùng git add . vì .gitignore hiện tại chưa bao phủ mọi file trong các thư mục đó.

```bash
git add configs/final_evaluation.json src/evaluation/final_evaluation.py src/models/predict_frozen.py tests/test_final_evaluation.py docs/final_evaluation.md notebooks/03_Modeling_Baselines/04_final_evaluation.ipynb
git diff --cached --stat
git commit -m "Add model freeze, held-out evaluation and event inference"
```
