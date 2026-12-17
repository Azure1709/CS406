# Lunglens

**Phát hiện vùng mờ phổi trên ảnh X-quang với YOLO**

**[Mở ứng dụng Lunglens](https://lunglens-cs406.streamlit.app/)** · [Mã nguồn bản triển khai](https://github.com/Azure1709/CS406)

**Môn học:** Xử lý ảnh · **Mã lớp:** CS406.R11

| STT | MSSV | Họ và tên |
| ---: | :--- | :--- |
| 1 | 23520004 | Đinh Lê Bình An |
| 2 | 23521436 | Bùi Ngọc Thiên Thanh |
| 3 | 23521579 | Nguyễn Thị Minh Tiến |

Đồ án nghiên cứu câu hỏi: **Khi giữ nguyên trọng số YOLO, tiền xử lý ảnh X-quang có giúp mô hình khoanh vùng mờ phổi chính xác hơn so với ảnh gốc không?** Nhóm so sánh các phương pháp trên cùng tập ảnh, xét cả độ chính xác định vị và thời gian xử lý. **Bản demo dùng YOLOv8s đã huấn luyện**; cấu hình YOLO11s dành cho thí nghiệm huấn luyện mới.

Ứng dụng Streamlit nhận ảnh PNG/JPEG và hiển thị ảnh sau xử lý, khung dự đoán, điểm tin cậy và thời gian chạy. Có thể so sánh hai cách xử lý trên cùng một ảnh.

> **Chỉ dùng cho học tập, không dùng để chẩn đoán.** Vùng mờ không đồng nghĩa với viêm phổi. Không có khung dự đoán cũng không loại trừ bệnh. Chỉ tải lên ảnh đã khử định danh và được phép chia sẻ.

[Chạy trên máy](#1-chạy-trên-máy) · [Chuẩn bị mô hình](#2-chuẩn-bị-mô-hình) · [Deploy Streamlit](#3-deploy-lên-streamlit-community-cloud) · [Thực nghiệm](#4-thực-nghiệm) · [Kết quả](#5-kết-quả) · [Xử lý lỗi](#6-xử-lý-lỗi)

## 1. Chạy trên máy

Để chạy giao diện đang triển khai, dùng `git clone https://github.com/Azure1709/CS406.git` rồi `cd CS406` trong PowerShell. Các lệnh sau chạy tại thư mục chứa [app.py](./app.py). Ví dụ này dùng Python 3.11 trên Windows và gọi trực tiếp Python trong môi trường ảo, không cần kích hoạt môi trường.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

**Có thể chạy ngay sau khi cài thư viện.** Nhánh `main` đã có mô hình và 11 cấu hình tiền xử lý. Không cần tải bộ dữ liệu, huấn luyện lại hoặc nhập API key.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở địa chỉ trong terminal (thường là [localhost:8501](http://localhost:8501)).

1. Dùng ảnh mẫu RSNA có sẵn hoặc tải lên ảnh PNG/JPEG đã khử định danh (tối đa 10 MB và 16 triệu điểm ảnh). Xóa tệp đã chọn để quay lại ảnh mẫu.
2. Chọn **Phương pháp xử lý**. Bật **So sánh hai phương pháp** để đối chiếu M0 với M4 hoặc một cặp khác. Giữ cùng ngưỡng tin cậy cho cả hai nếu muốn so sánh tác động của tiền xử lý.
3. Nhấn **Phân tích ảnh**. Chuyển giữa **Ảnh gốc**, **Sau xử lý** và **Kết quả**. Khung cam kèm điểm tin cậy là dự đoán của mô hình, không phải xác suất mắc bệnh. Dùng các nút dưới ảnh để phóng to hoặc tải ảnh PNG.
4. Khi đổi phương pháp, ngưỡng hay ảnh, kết quả cũ được bỏ đi. Nhấn **Phân tích ảnh** để chạy lại.

## 2. Chuẩn bị mô hình

[app.py](./app.py) tìm các thư mục bắt đầu bằng `M` có cả `run.json` và `val/metrics.json`. Khi tải ảnh, ứng dụng đọc đường dẫn trọng số từ `run.json` và kiểm tra SHA-256 trước khi nạp mô hình. Ví dụ bộ tệp tối thiểu cho M0:

```text
runs/m06/
├── shared/
│   └── best.pt
└── M0/
    ├── run.json          # checkpoint = ../shared/best.pt
    └── val/
        └── metrics.json  # chứa confidence mặc định
```

### Trọng số đi kèm

- **Nguồn:** [Sudhar-007/RSNA-pneumonia-detection – best.pt](https://github.com/Sudhar-007/RSNA-pneumonia-detection/blob/237c7343f59c8c0fd264415ded9d4f6f9113eb61/best.pt), YOLOv8s một lớp (`pneumonia`). Xem [giấy phép kèm trọng số](./runs/m06/shared/LICENSE.txt).
- **Bản dùng trong ứng dụng:** [runs/m06/shared/best.pt](./runs/m06/shared/best.pt) (22.520.227 byte), dùng chung cho 11 cấu hình. SHA-256 khớp với cả 11 tệp cấu hình đã lưu trong [kết quả RSNA_val](./runs/rsna_val_v8/_runs/).
- **Cấu hình demo:** [runs/m06](./runs/m06/) dùng đường dẫn tương đối, các bước xử lý giống lần đánh giá đã lưu và ngưỡng mặc định 0,25. Tệp `val/metrics.json` của demo chỉ chứa ngưỡng, không phải kết quả validation mới.

Có thể kiểm tra tệp sau khi clone:

```powershell
Get-FileHash runs/m06/shared/best.pt -Algorithm SHA256
```

Giá trị mong đợi: `f3374b31ed58cea9d6aec053d8fdb3b2c0ce1775c3a2046ee5e2004f54a27fc2`. Nếu tệp bị thiếu hoặc sai, khôi phục đúng bản từ GitHub thay vì sửa mã băm. Không nạp trọng số không rõ nguồn gốc.

Để dùng mô hình riêng, tạo một thư mục kết quả khác theo [mục 4](#4-thực-nghiệm), chạy đến hết bước `val` rồi nhập đường dẫn đó vào **Cài đặt → Thư mục mô hình**. Không ghi đè bộ demo.

## 3. Deploy lên Streamlit Community Cloud

Ứng dụng chạy từ [Azure1709/CS406](https://github.com/Azure1709/CS406), bản fork của [BinhAnndapoet/CS406](https://github.com/BinhAnndapoet/CS406). Nếu tạo bản fork khác, chọn repository của bạn ở bước 2. Không đưa lên GitHub ảnh riêng tư, dữ liệu định danh hay khóa truy cập.

1. Đăng nhập [Streamlit Community Cloud](https://share.streamlit.io/) và kết nối tài khoản GitHub có [quyền Admin](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account) trên repository. Nếu chỉ có quyền push, hãy nhờ chủ repo deploy hoặc tạo bản fork trên tài khoản của bạn.
2. Chọn **Create app → Yup, I have an app**. Điền các trường sau:

   | Trường | Giá trị |
   | --- | --- |
   | Repository | `Azure1709/CS406` |
   | Branch | `main` hoặc nhánh đã push |
   | Main file path | `app.py` |
   | Advanced settings → Python version | `3.14` để dùng bộ thư viện CPU cho Cloud (Linux x86-64) |
   | Secrets | Để trống nếu dùng mô hình trong repository như trên |

3. Chọn **Save → Deploy**. Streamlit cài thư viện Python từ [requirements.txt](./requirements.txt) và thư viện hệ thống cho OpenCV từ [packages.txt](./packages.txt). Không nhập đường dẫn Windows vào cấu hình Cloud.
4. Mở URL `*.streamlit.app` do hệ thống cấp. Giữ thiết bị `cpu`, bật so sánh rồi bấm **Phân tích ảnh** với ảnh mẫu để kiểm tra cả hai cột. Ứng dụng chỉ nạp trọng số khi bấm phân tích.
5. Kiểm tra quyền xem ứng dụng trước khi chia sẻ URL. Khi cập nhật, push lên đúng nhánh đã cấu hình và xem nhật ký trong **Manage app** nếu có lỗi. Nếu app chạy từ bản fork, thay đổi trên repo gốc không tự cập nhật bản fork.

Trên CPython 3.14 Linux x86-64, [requirements.txt](./requirements.txt) dùng NumPy 2.3.5, PyTorch 2.10.0 / torchvision 0.25.0 cho CPU và [Ultralytics bản headless](https://docs.ultralytics.com/quickstart/) 8.4.19 với OpenCV không cần giao diện đồ họa. Không cài thêm `opencv-python` vào môi trường này vì hai bản cùng cung cấp module `cv2`. Để huấn luyện và đánh giá bằng [experiment.py](./experiment.py), dùng Python 3.11–3.13 với Ultralytics 8.3.161 và PyTorch tương ứng.

Tài liệu Streamlit: [Cấu trúc repository](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Khai báo thư viện](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) · [Các bước triển khai](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## 4. Thực nghiệm

### Dữ liệu và phương pháp

Nguồn dữ liệu: [RSNA Pneumonia Detection Challenge 2018](https://www.rsna.org/artificial-intelligence/ai-image-challenge/rsna-pneumonia-detection-challenge-2018). Xem điều khoản sử dụng và ghi nguồn tại trang tải. Tham khảo: Shih và cộng sự (2019), [Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia](https://doi.org/10.1148/ryai.2019180041).

Đây là bài toán phát hiện **một lớp** (`0 = lung_opacity`). Mỗi ảnh có thể có nhiều khung hoặc không có khung nào. Các phép biến đổi thay đổi cường độ điểm ảnh, không di chuyển khung nhãn.

| Mã | Phương pháp | Mục đích |
| --- | --- | --- |
| M0 | Ảnh gốc | Mốc đối chứng |
| M1 | Cân bằng histogram (HE) | Phân bố lại mức xám toàn ảnh |
| M2 | CLAHE | Tăng tương phản cục bộ, giới hạn khuếch đại |
| M3 | Hiệu chỉnh gamma | Làm sáng hoặc tối các mức xám trung gian |
| M4 | Wavelet | Điều chỉnh hệ số chi tiết theo thang tần số |
| M5 | Lọc đồng hình (Homomorphic) | Điều chỉnh thành phần tần số thấp và cao trong miền log |
| M6 | Kết hợp hai bước | Thử 5 cặp có thứ tự: M2→M3, M2→M4, M5→M2, M5→M3, M5→M4 |

Cách triển khai nằm trong [rsna/preprocess.py](./rsna/preprocess.py); các tham số thử nghiệm và thứ tự kết hợp nằm trong [rsna/search.py](./rsna/search.py).

### Chuẩn bị dữ liệu

Ví dụ dùng ảnh trong `data/images` và nhãn YOLO trong `data/labels`. Mỗi ảnh có một tệp `.txt` cùng tên, mỗi dòng là `0 cx cy width height` chuẩn hóa theo kích thước ảnh. Dùng tệp rỗng cho ảnh âm tính. Tạo `data/groups.csv` với hai cột `image_id,group_id`: ID ảnh là tên tệp bỏ phần mở rộng, các ảnh cùng bệnh nhân dùng chung mã nhóm.

```powershell
.\.venv\Scripts\python.exe prepare.py --images data/images --yolo-labels data/labels --groups data/groups.csv
.\.venv\Scripts\python.exe inspect_dataset.py --prepared data/prepared
```

Nếu dùng nhãn CSV gốc, thay `--yolo-labels data/labels` bằng `--rsna-csv data/stage_2_train_labels.csv` với các cột `patientId,x,y,width,height,Target`. Nếu chỉ có ID ảnh, có thể thay `--groups data/groups.csv` bằng `--allow-image-split`, nhưng khi đó không bảo đảm các tập tách biệt theo bệnh nhân.

[prepare.py](./prepare.py) loại ảnh trùng hoàn toàn, nhóm ảnh theo thông tin đã cung cấp và mã băm cảm nhận, rồi chia phân tầng theo nhóm với tỷ lệ xấp xỉ **70% train / 15% validation / 15% test**, seed 42. Kiểm tra thống kê trong `data/prepared/manifest.json` và ảnh có khung nhãn trong `data/preview` trước khi huấn luyện.

### Huấn luyện và đánh giá

[config.yaml](./config.yaml) mặc định dùng YOLO11s, kích thước 640, tối đa 100 epoch, batch 16 và AdamW. Ví dụ dưới đây dùng GPU số 0; đổi đồng nhất thành `--device cpu` nếu không có GPU. Không huấn luyện trên Community Cloud.

```powershell
.\.venv\Scripts\python.exe experiment.py train-baseline --runs runs/experiment --device 0
.\.venv\Scripts\python.exe experiment.py val --runs runs/experiment --device 0 --profile quick --methods M0 M4
.\.venv\Scripts\python.exe experiment.py test --runs runs/experiment --device 0 --profile quick --methods M0 M4
```

- **Đã có mô hình một lớp khác:** bỏ qua `train-baseline`. Thêm `--checkpoint weights/best.pt --checkpoint-provenance "…"` vào lệnh `val`, thay dấu ba chấm bằng nguồn mô hình, dữ liệu huấn luyện và căn cứ xác nhận không trùng validation/test.
- **Thực nghiệm đầy đủ:** thay `--profile quick --methods M0 M4` bằng `--profile full` trong cả hai lệnh `val` và `test` để chạy M0–M6. Khi đổi cấu hình sau một lần chạy, dùng thư mục `--runs` mới cho cả quy trình.
- **Đọc kết quả:** [experiment.py](./experiment.py) giữ nguyên trọng số, chọn cấu hình theo mAP@50–95 trên validation, lưu lựa chọn và ngưỡng trong `runs/experiment/selection.json`, rồi áp dụng trên test. Các báo cáo CSV nằm trong `runs/experiment/summary`.

Để dự đoán một ảnh từ dòng lệnh, thay `sample.png` bằng đường dẫn ảnh thực:

```powershell
.\.venv\Scripts\python.exe infer.py --run runs/m06/M0 --image sample.png --device cpu --out prediction.png
```

## 5. Kết quả

[Bảng kết quả RSNA_val](./runs/rsna_val_v8/summary.csv) ghi nhận **5.337 ảnh** (1.203 ảnh có nhãn vùng mờ, 4.134 ảnh không có nhãn vùng mờ). Đây là lần đánh giá với 11 cấu hình cố định, không phải báo cáo test của quy trình tìm tham số ở mục 4. Trọng số trùng với gói YOLOv8s ở mục 2. Chưa xác minh tập này tách biệt hoàn toàn với dữ liệu huấn luyện của tác giả mô hình.

| Cấu hình | mAP@50 (%) | mAP@50–95 (%) | Thời gian trung vị (ms/ảnh) |
| --- | ---: | ---: | ---: |
| M0 · Ảnh gốc | **41,50** | 17,51 | **9,24** |
| M1 · HE | 34,34 | 13,24 | 10,12 |
| M2 · CLAHE | 39,39 | 16,17 | 14,61 |
| M3 · Gamma | 39,46 | 16,62 | 9,63 |
| M4 · Wavelet | 41,48 | **17,53** | 14,69 |
| M5 · Homomorphic | 40,38 | 17,01 | 146,76 |
| M6.1 · M2 → M3 | 39,28 | 16,23 | 15,06 |
| M6.2 · M2 → M4 | 39,30 | 16,18 | 20,30 |
| M6.3 · M5 → M2 | 38,64 | 15,95 | 145,03 |
| M6.4 · M5 → M3 | 38,64 | 16,31 | 140,41 |
| M6.5 · M5 → M4 | 40,33 | 16,98 | 149,21 |

**Cách đọc:** mAP@50 đánh giá độ chính xác phát hiện tại ngưỡng chồng lấp IoU 0,50; mAP@50–95 lấy trung bình qua các ngưỡng 0,50 đến 0,95, bước 0,05. Thời gian gồm tiền xử lý và dự đoán trên máy đo, không gồm đọc tệp và không đại diện cho tốc độ trên Cloud.

M4 nhỉnh hơn M0 khoảng **0,02 điểm phần trăm** ở mAP@50–95 nhưng chậm hơn khoảng **5,45 ms/ảnh**. Chênh lệch này chưa đủ để kết luận Wavelet tốt hơn một cách ổn định. M0 là mốc phù hợp để trình diễn khi ưu tiên tốc độ.

> **Giới hạn đánh giá:** trong [rsna/evaluation.py](./rsna/evaluation.py), nhánh tính mAP dùng ảnh của từng phương pháp, nhưng nhánh tính Precision, Recall và F1 ưu tiên đường dẫn ảnh gốc khi bản ghi có trường `source`. Các chỉ số theo ngưỡng trong bảng CSV trùng nhau giữa các phương pháp. Không dùng chúng để kết luận về tác động của tiền xử lý trước khi đánh giá lại nhánh này.

## 6. Xử lý lỗi

| Hiện tượng | Cách kiểm tra |
| --- | --- |
| `ModuleNotFoundError` khi import, log có `Building numpy==2.2.6` trên Python 3.14 | Kiểm tra đúng nhánh đang deploy có khai báo NumPy 2.3.5 cho Python 3.14. Sau khi cập nhật, kiểm tra **Manage app → Cloud logs**. Nếu vẫn thấy log cũ, chọn **Reboot app**. |
| Không tìm thấy cấu hình mô hình | Kiểm tra nhánh GitHub, thư mục `runs/m06` và hai tệp JSON của từng phương pháp. Linux phân biệt chữ hoa và thường. |
| `FileNotFoundError` khi tải ảnh | Kiểm tra `shared/best.pt` đã được push và `checkpoint` trong `run.json` là `../shared/best.pt`, không phải đường dẫn máy cũ. |
| `Checkpoint changed` | Đối chiếu `Get-FileHash runs/m06/shared/best.pt -Algorithm SHA256` với `checkpoint_sha256`. Khôi phục đúng bộ tệp cùng lần chạy. |
| `libGL.so.1` hoặc lỗi import `cv2` | Kiểm tra [packages.txt](./packages.txt) ở gốc repository và nhật ký cài đặt. Xem [hướng dẫn OpenCV của Streamlit](https://docs.streamlit.io/knowledge-base/dependencies/libgl). |
| Lỗi CUDA hoặc thiếu bộ nhớ | Chọn `cpu`, thử một phương pháp trước và xem nhật ký trong **Manage app**. |
| `Protocol changed` | Giữ nguyên tham số giữa `val` và `test`, hoặc bắt đầu thí nghiệm khác trong thư mục `--runs` mới. |
