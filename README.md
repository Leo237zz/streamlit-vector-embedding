# Dashboard Vector Embedding và PCA

Dashboard so sánh mức độ tương đồng giữa các họ tên bằng vector embedding 384 chiều. Hai đồ thị PCA dùng chung kết quả giảm chiều.

## Chạy trên máy

Mở PowerShell hoặc Terminal tại thư mục chứa `app.py` và chạy lần lượt.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Chọn dữ liệu

- **Dữ liệu báo cáo** mở sẵn bốn vector gốc và ảnh minh chứng từ Taubyte.
- **Danh sách tùy chỉnh** cho phép nhập tên tham chiếu, chẳng hạn Nguyễn Hoài An. Nhập tên đối chiếu mỗi dòng một tên, tải tệp danh sách hoặc dùng cả hai, rồi bấm **Phân tích danh sách**.
- Tệp TXT dùng mỗi dòng một tên. Tệp CSV hoặc XLSX có thể dùng một cột tên hoặc cột tiêu đề **Họ và tên**, **Họ tên**, **Tên**, **Name**. Với XLSX, ứng dụng đọc trang tính đầu tiên.
- Các mục trùng được gộp, khoảng trắng thừa được chuẩn hóa, và tên tham chiếu được loại khỏi danh sách đối chiếu. Kết quả bao gồm tất cả các tên hợp lệ sau bước này.

Lần đầu phân tích tùy chỉnh, ứng dụng tải mô hình ONNX all-MiniLM-L6-v2 lượng tử hóa và bộ tách từ từ Hugging Face. Việc tạo vector chạy trong tiến trình Streamlit, trên máy bạn khi chạy cục bộ hoặc trên máy chủ của app khi triển khai. Hai tệp mô hình được lưu vào bộ nhớ đệm của môi trường chạy.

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
