# Vector PCA · So sánh đối tượng bằng embedding

Dashboard Streamlit để so sánh một đối tượng tham chiếu với nhiều đối tượng tham gia, xem độ tương đồng cosine và khám phá không gian PCA 2D/3D. Phù hợp cho học tập và trình bày cách biểu diễn họ tên hoặc nội dung ngắn bằng vector 384 chiều.

## Chức năng

- Nhập trực tiếp đối tượng tham chiếu và danh sách tham gia; tải TXT, CSV, XLSX hoặc kết hợp cả nhập tay và tệp.
- Tạo embedding trong trình duyệt bằng mô hình lượng tử hóa `Xenova/all-MiniLM-L6-v2`.
- Đổi đối tượng tham chiếu, chọn nhiều đối tượng tham gia hoặc chọn tất cả; không đặt giới hạn số lượng đối tượng trong ứng dụng.
- Tính cosine trên vector gốc 384 chiều, xếp hạng và hiển thị phép thay số theo từng cặp.
- Biểu đồ PCA tương tác dùng chung hệ trục cho hai chế độ 2D/3D, có tùy chọn nối đến điểm tham chiếu.
- Xuất vector JSON, bảng cosine CSV và tọa độ PCA CSV; biểu đồ có nút xuất PNG của Plotly.
- Giao diện nền trắng, navy và màu kem theo phong cách doFiin; sidebar có thể thu gọn thành icon.

## Công nghệ

| Thành phần | Công nghệ |
| --- | --- |
| Giao diện | Streamlit |
| Biểu đồ | Plotly |
| Tạo vector | Transformers.js trong trình duyệt |
| Tính toán | NumPy, pandas; PCA bằng SVD |
| Đọc Excel | openpyxl |
| Kiểm thử giao diện | unittest, Streamlit AppTest |

Không cần FastAPI, database, tài khoản hoặc API key để sử dụng dự án này.

## Chạy local

Chuẩn bị Python 3.12 — phiên bản đã dùng để kiểm tra dự án — cùng `pip` và `venv`. Cần Internet ở lần đầu phân tích tùy chỉnh để tải mô hình và tokenizer từ Hugging Face.

```bash
git clone https://github.com/Leo237zz/streamlit-vector-embedding.git
cd streamlit-vector-embedding
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.port 8503
```

Mở [http://127.0.0.1:8503](http://127.0.0.1:8503). Dừng app bằng `Ctrl+C`.

Trên Windows PowerShell, tạo môi trường bằng `py -3.12 -m venv .venv`, rồi dùng `.venv\Scripts\Activate.ps1` thay cho lệnh `source`. Các lệnh `python -m ...` phía sau giữ nguyên. Nếu không kích hoạt môi trường, có thể gọi trực tiếp `.venv\Scripts\python.exe`.

## Sử dụng

### 1. Nhập đối tượng

Ở chế độ tùy chỉnh, trình duyệt tải Transformers.js và mô hình all-MiniLM-L6-v2 lượng tử hóa, sau đó tạo vector cho từng tên và gửi kết quả về ứng dụng để tính cosine và PCA. Lần đầu cần kết nối mạng để tải thư viện và mô hình; thời gian xử lý phụ thuộc vào trình duyệt và thiết bị. Chế độ dữ liệu báo cáo dùng bốn vector Taubyte đã lưu sẵn.

Màn hình mặc định dùng **Danh sách tùy chỉnh**, điền sẵn dữ liệu có thể sửa:

- **Tham chiếu:** Nguyễn Thị Thúy Toàn.
- **Tham gia:** Châu Tuấn Thành, Vũ Thị Hà Nhi, Hoàng Quang Huy.

Nhập một đối tượng tham chiếu, mỗi đối tượng tham gia một dòng rồi bấm **Phân tích danh sách**. Đối tượng có thể là họ tên hoặc nội dung ngắn; đầu vào mẫu không phải danh sách bắt buộc.

Có thể sử dụng riêng ô nhập, riêng tệp hoặc cả hai. App gộp danh sách tham gia, chuẩn hóa Unicode/khoảng trắng, loại trùng không phân biệt hoa thường và loại đối tượng tham chiếu khỏi danh sách tham gia. Cần ít nhất một đối tượng tham gia khác tham chiếu.

> Nếu chỉ muốn dùng tệp, hãy xóa các đối tượng mẫu đang có trong ô nhập; nếu không, chúng vẫn được gộp vào danh sách phân tích.

| Tệp | Quy tắc đọc |
| --- | --- |
| TXT | Mỗi dòng một đối tượng; hỗ trợ UTF-8/UTF-16 theo bộ đọc hiện tại |
| CSV | Một cột không cần tiêu đề, hoặc cột có tiêu đề tên được nhận diện |
| XLSX | Đọc trang tính đầu tiên; quy tắc cột giống CSV |

Tiêu đề cột được hỗ trợ gồm `Họ và tên`, `Họ tên`, `Tên`, `Name`, `Full Name`, `Student Name` và `Họ tên sinh viên`. Tệp nhiều cột phải có tiêu đề được nhận diện. Streamlit giới hạn tệp tải lên ở 200 MB/tệp trong [cấu hình](.streamlit/config.toml).

### 2. Chọn lại đối tượng

Mở **Tùy chọn lại trong danh sách đã phân tích** để đổi tham chiếu hoặc chọn một nhóm đối tượng tham gia. **Chọn tất cả** khôi phục tất cả đối tượng khác tham chiếu; bỏ chọn hết sẽ tạm ẩn phân tích và yêu cầu chọn lại.

Các lựa chọn cập nhật biểu đồ và bảng bằng vector đã tạo, không cần tải lại mô hình. Chọn một tập con sẽ tính lại PCA trên tập con đó nên tọa độ có thể thay đổi.

Nội dung nhập và tệp tải lên được giữ trong phiên khi đổi nguồn. Tệp khôi phục có nhãn **Tệp đang giữ** và nút bỏ tệp. Khi sửa đầu vào, app cảnh báo kết quả bên dưới thuộc lần phân tích trước; nếu phân tích thất bại, app ẩn kết quả và nút xuất cũ cho đến lần thành công tiếp theo.

### 3. Xem kết quả

| Mục sidebar | Nội dung |
| --- | --- |
| **Tổng quan** | Chỉ số tóm tắt, PCA 2D/3D, đường nối đến T0, xếp hạng cosine và phương sai giải thích |
| **Dữ liệu vector** | Chọn từng đối tượng để xem 384 thành phần, xem trước bốn phần tử đầu và tải JSON |
| **Công thức và kết quả** | Công thức, phép thay số từng cặp, bảng cosine đầy đủ và tọa độ PCA; tải CSV |

`T0` luôn là đối tượng tham chiếu trong lựa chọn hiện tại. Xếp hạng tóm tắt chỉ hiển thị tối đa tám đối tượng; bảng đầy đủ vẫn chứa tất cả đối tượng đã chọn.

## Dữ liệu và phương pháp

Luồng xử lý tùy chỉnh:

```text
Nhập / tải tệp → Chuẩn hóa và gộp đối tượng → Embedding ONNX 384 chiều
                                                ↓
                              Chọn tham chiếu và các đối tượng tham gia
                                                ↓
                                   Cosine + PCA → Biểu đồ / xuất tệp
```

- **Cosine:** tích vô hướng chia tích độ dài của hai vector, tính trên đủ 384 chiều.
- **PCA:** trừ trung bình từng chiều, chạy SVD rồi chiếu lên tối đa ba trục có phương sai lớn nhất. Hai biểu đồ dùng cùng kết quả PCA; trục thiếu khi có ít đối tượng được điền bằng 0.
- **Mô hình:** Transformers.js tải mô hình lượng tử hóa trong [browser_embedder/index.html](browser_embedder/index.html), dùng mean pooling và chuẩn hóa vector.
- **Nguồn báo cáo:** lựa chọn **Dữ liệu báo cáo** dùng bốn vector có sẵn trong [embedding_vectors.json](embedding_vectors.json) và ảnh Taubyte trong `assets/`. Đây là nguồn riêng, không phải kết quả ONNX được tạo lại từ các tên điền sẵn; không nên kỳ vọng hai nguồn cho số liệu giống nhau.

Mô hình được tải và chạy trong trình duyệt; vector được gửi về ứng dụng để phân tích. Kết quả và đầu vào tùy chỉnh nằm trong phiên, không có cơ chế lưu danh sách vào database.

## Cấu trúc dự án

```text
app.py                      Giao diện và điều phối phân tích
analysis.py                 Cosine, PCA, dữ liệu tham chiếu báo cáo
embedding_model.py          Tải và chạy mô hình ONNX
browser_embedder/           Tạo embedding trong trình duyệt
name_inputs.py              Đọc tệp, chuẩn hóa, gộp và loại trùng
embedding_vectors.json      Bốn vector báo cáo gốc
theme.py                    Font, sidebar và trạng thái điều hướng
assets/                     CSS, font và ảnh Taubyte
.streamlit/config.toml      Theme, localhost và giới hạn tải tệp
tests/test_ui_preservation.py  Kiểm thử các luồng giao diện
```

## Kiểm thử

Sau khi cài `requirements.txt`, chạy tại thư mục gốc:

```bash
python -B -m unittest discover -s tests -v
```

Bộ test kiểm tra chuyển trang, 2D/3D, xuất dữ liệu, nhập/tải ba định dạng, chọn tham chiếu, hơn 100 đối tượng, bảo toàn đầu vào/tệp khi đổi nguồn và xử lý lỗi. Các test tạo vector tùy chỉnh dùng mô hình được mock; chúng không thay cho kiểm tra chất lượng embedding thực tế.

## Giới hạn và xử lý sự cố

- **Không tải được mô hình:** kiểm tra kết nối mạng trong trình duyệt rồi thử phân tích lại. Chế độ dữ liệu báo cáo không cần tải mô hình.
- **Tệp nhiều cột báo lỗi:** thêm tiêu đề cột được hỗ trợ; với XLSX kiểm tra trang tính đầu tiên.
- **App báo kết quả cũ:** bấm **Phân tích danh sách** sau khi sửa nội dung hoặc thay tệp.
- **Nhiều đối tượng xử lý chậm:** ứng dụng không chặn số lượng, nhưng RAM, CPU, thời gian SVD và việc render biểu đồ vẫn là giới hạn thực tế.
- **Diễn giải kết quả:** cosine đo độ gần của biểu diễn văn bản, không xác minh danh tính; khoảng cách trên PCA không thay thế cosine gốc. Mô hình không được fine-tune riêng cho họ tên Việt.
- **Triển khai:** repo có cấu hình chạy localhost, chưa có cấu hình triển khai production được xác nhận. Khi chạy trên server, vector và dữ liệu phiên được xử lý tại server; embedding được tạo trong trình duyệt.

## Đóng góp và giấy phép

Khi sửa chức năng, bổ sung test cho luồng tương ứng và chạy bộ kiểm thử trước khi gửi pull request. Tránh đưa cache mô hình, môi trường ảo và dữ liệu riêng vào commit.

Repo chưa có tệp giấy phép cho toàn bộ mã nguồn. Giấy phép font có tại [assets/fonts](assets/fonts); quyền sử dụng mô hình phụ thuộc giấy phép của mô hình tương ứng.
