# Dashboard Vector Embedding và PCA

Dashboard so sánh mức độ tương đồng giữa các họ tên bằng vector embedding 384 chiều. Hai đồ thị PCA dùng chung kết quả giảm chiều.

## Chạy trên máy

Mở PowerShell hoặc Terminal tại thư mục chứa `app.py` và chạy lần lượt.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Giao diện

Giao diện dùng phong cách doFiin: nền trắng, chữ navy, điểm nhấn màu kem và font Geist / Space Grotesk có sẵn trong repo. Sidebar chứa ba mục phân tích và có thể thu gọn còn biểu tượng bằng nút ở đầu thanh bên. Nguồn dữ liệu nằm trong sidebar; lựa chọn vector, cặp so sánh và chế độ biểu đồ được giữ khi chuyển mục.

## Chọn dữ liệu

- **Dữ liệu báo cáo** mở sẵn bốn vector gốc và ảnh minh chứng từ Taubyte.
- **Danh sách tùy chỉnh** cho phép nhập tên tham chiếu, chẳng hạn Nguyễn Hoài An. Nhập tên đối chiếu mỗi dòng một tên, tải tệp danh sách hoặc dùng cả hai, rồi bấm **Phân tích danh sách**.
- Tệp TXT dùng mỗi dòng một tên. Tệp CSV hoặc XLSX có thể dùng một cột tên hoặc cột tiêu đề **Họ và tên**, **Họ tên**, **Tên**, **Name**. Với XLSX, ứng dụng đọc trang tính đầu tiên.
- Các mục trùng được gộp, khoảng trắng thừa được chuẩn hóa, và tên tham chiếu được loại khỏi danh sách đối chiếu. Kết quả bao gồm tất cả các tên hợp lệ sau bước này.
- Màn hình mặc định mở sẵn hai ô **Nhập đối tượng tham chiếu (T0)** và **Nhập các đối tượng tham gia**. Nhập trực tiếp, mỗi đối tượng tham gia một dòng, rồi bấm **Phân tích danh sách**.
- Trong **Tùy chọn lại trong danh sách đã phân tích**, có thể đổi đối tượng tham chiếu hoặc chọn lại các đối tượng tham gia. Mặc định chọn toàn bộ; nút **Chọn tất cả** khôi phục toàn bộ danh sách tham gia. Đối tượng tham chiếu không tự so sánh với chính nó.
- Không đặt giới hạn số lượng đối tượng tham gia. Để nhập danh sách mới, dùng **Danh sách tùy chỉnh**, nhập trực tiếp hoặc tải TXT/CSV/XLSX rồi bấm **Phân tích danh sách**. Thời gian tạo embedding và PCA phụ thuộc kích thước danh sách và tài nguyên máy.
- Đổi tham chiếu hoặc danh sách tham gia tự cập nhật biểu đồ, xếp hạng và dữ liệu xuất theo lựa chọn hiện tại; không cần tạo lại embedding. Nếu bỏ chọn hết, ứng dụng yêu cầu chọn ít nhất một đối tượng tham gia.
- Nội dung nhập và tệp tải lên được giữ trong phiên khi chuyển nguồn dữ liệu. Tệp được khôi phục hiển thị dưới dạng **Tệp đang giữ**, có nút bỏ tệp riêng.
- Khi sửa đầu vào, ứng dụng ghi rõ nếu đang hiển thị kết quả của lần phân tích trước. Nếu phân tích thất bại, biểu đồ và dữ liệu xuất cũ được ẩn cho đến lần phân tích thành công tiếp theo.

Ở chế độ tùy chỉnh, trình duyệt tải Transformers.js và mô hình all-MiniLM-L6-v2 lượng tử hóa, sau đó tạo vector cho từng tên và gửi kết quả về ứng dụng để tính cosine và PCA. Lần đầu cần kết nối mạng để tải thư viện và mô hình; thời gian xử lý phụ thuộc vào trình duyệt và thiết bị. Chế độ dữ liệu báo cáo dùng bốn vector Taubyte đã lưu sẵn.

## Xem và xuất kết quả

- **Tổng quan** có biểu đồ PCA tương tác, nút chuyển 2D/3D, tùy chọn nối đến T0 và xếp hạng cosine.
- **Dữ liệu vector** hiển thị đủ 384 thành phần cho từng họ tên và cho phép tải JSON.
- **Công thức và kết quả** có phép thay số theo từng cặp, bảng đầy đủ cosine và tọa độ PCA cùng nút tải CSV.
- Với ít hơn bốn tên, các trục PCA còn thiếu được hiển thị với tọa độ bằng 0. Cosine luôn tính trên vector gốc 384 chiều.

## Cập nhật repo GitHub đã có

Giải nén rồi chép nội dung vào thư mục repo hiện tại, giữ thư mục ẩn `.streamlit` và thư mục `.git` của repo. Mở PowerShell tại đó, rồi chạy:

```powershell
git add .
git commit -m "Add custom name input and batch upload"
git push
```
