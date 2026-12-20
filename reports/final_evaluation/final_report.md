# Đánh giá cuối cùng

Test gồm 1353 mẫu Human thuộc 3 nhóm. PhoBERT SC1 đã chốt đạt Macro-F1 0.6342, chênh +0.0849 so với Validation. Đứng đầu bảng Test là phobert_sc3 (0.6392). Giữ nguyên mô hình đã khóa.

| Mô hình | Val F1 macro | Test F1 macro | F1 weighted | Accuracy |
|---|---:|---:|---:|---:|
| phobert_sc3 | 0.5363 | 0.6392 | 0.6442 | 0.6452 |
| phobert_sc4 | 0.5377 | 0.6352 | 0.6405 | 0.6393 |
| phobert_sc1 | 0.5492 | 0.6342 | 0.6389 | 0.6423 |
| ensemble_sc1 | 0.5457 | 0.6338 | 0.6392 | 0.6415 |
| svm_sc3 | 0.4877 | 0.5754 | 0.5838 | 0.5846 |
| svm_sc4 | 0.4924 | 0.5709 | 0.5808 | 0.5854 |
| svm_sc1 | 0.4660 | 0.5213 | 0.5289 | 0.5314 |
| sc1_linear_svm_default | 0.4330 | 0.4704 | 0.4778 | 0.4893 |
| dummy_stratified | 0.3334 | 0.3194 | 0.3236 | 0.3252 |
| dummy_majority | 0.2177 | 0.1746 | 0.1858 | 0.3548 |

## Tác động của tiền xử lý

- svm sc3 - sc1 đạt Δ Macro-F1 +0.0541.
- svm sc4 - sc3 đạt Δ Macro-F1 -0.0045.
- phobert sc3 - sc1 đạt Δ Macro-F1 +0.0050.
- phobert sc4 - sc3 đạt Δ Macro-F1 -0.0040.

Các cấu hình được tối ưu riêng nên chênh lệch còn chịu ảnh hưởng của siêu tham số.

## So sánh bắt cặp

- phobert_sc1 trừ svm_sc4 đạt +0.0632, KTC 95% [-0.0377, +0.0739].
- phobert_sc3 trừ phobert_sc4 đạt +0.0040, KTC 95% [+0.0003, +0.0370].
- phobert_sc3 trừ svm_sc3 đạt +0.0638, KTC 95% [+0.0429, +0.1037].

Bootstrap 1.000 lần theo group_id, seed 42. Ít nhóm có thể làm khoảng ước lượng thiếu ổn định. Hai cặp xác định theo thứ hạng Test chỉ dùng để thăm dò. Khoảng chứa 0 chưa cho thấy chênh lệch rõ.

Khoảng cách giữa các tập có thể phản ánh khác biệt KOL. Cần lưu ý nguy cơ học theo sự kiện, tên riêng, lỗi cảm xúc hàm ẩn và khả năng nhận diện bình luận ngược chiều thấp trên Validation. Không giả định đầu vào PhoBERT đã tách từ ghép.