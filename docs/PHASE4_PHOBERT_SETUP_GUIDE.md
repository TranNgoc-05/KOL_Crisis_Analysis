# Hướng dẫn thiết lập môi trường và chạy PhoBERT

### Bước 1. Pull code từ GitHub

Mở Terminal tại thư mục project và chạy:

```bash
git switch feat/phase4-phobert-pipeline
git pull origin feat/phase4-phobert-pipeline
```

### Bước 2. Tải dữ liệu (Data)

Truy cập [Google Drive – Data](https://drive.google.com/drive/u/0/folders/1md-kvUSMLK-TD8K3blEbMzw2LtU1IpfJ) và tải toàn bộ folder `data` về.

Sau khi tải, đặt folder `data` vào đúng thư mục gốc của project.

### Bước 3. Kích hoạt môi trường ảo (venv)

Mở Terminal tại thư mục gốc của project.

**Nếu chưa có venv**, tạo môi trường ảo:

```bash
python3 -m venv .venv
```

**Kích hoạt venv trên Windows:**

```bash
.venv\Scripts\activate
```

**Kích hoạt venv trên macOS:**

```bash
source .venv/bin/activate
```

Sau khi kích hoạt thành công, Terminal sẽ hiển thị `(.venv)` ở đầu dòng lệnh.

**Lưu ý:** Nếu sử dụng macOS, nên dùng `python3` và `pip3` khi cần gọi Python hoặc pip từ Terminal. Sau khi kích hoạt venv, có thể sử dụng `python` và `pip` bình thường.

### Bước 4. Cài đặt thư viện

Cài đặt các thư viện cần thiết từ file `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Bước 5. Đăng nhập Hugging Face

Đăng nhập bằng Access Token vừa tạo:

```bash
hf auth login
```

Dán Access Token khi được yêu cầu.

Kiểm tra tài khoản đã đăng nhập thành công:

```bash
hf auth whoami
```

Nếu hiển thị thông tin tài khoản Hugging Face là đăng nhập thành công.

### Bước 6. Chạy thử pipeline PhoBERT

Chạy lệnh sau tại thư mục gốc của project để kiểm tra pipeline:

```bash
python -m src.models.train_phobert --config configs/phobert_config.yaml --step tune --scenarios sc4 --dry-run
```

Kiểm tra xem chương trình có chạy trơn tru, không phát sinh lỗi về cấu hình, dữ liệu hoặc môi trường hay không.

### Bước 7. Chọn Kernel và chạy Notebook 03_phobert_finetuning_and_validation

1. Mở các file Notebook (`.ipynb`) trong VS Code.
2. Chọn **Select Kernel** ở góc trên bên phải.
3. Chọn Python Environment tương ứng với `.venv` vừa tạo.
4. Kiểm tra Kernel đang sử dụng đúng môi trường ảo của project.
5. Tiến hành chạy các cell trong Notebook theo thứ tự.

**Lưu ý:** Cần đảm bảo đã hoàn thành các bước thiết lập môi trường và tải dữ liệu trước khi chạy Notebook.
