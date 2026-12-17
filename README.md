# Dashboard Vector Embedding và PCA

Dashboard trình bày Phần I của báo cáo. Dữ liệu gồm bốn vector gốc 384 chiều, xuất từ Taubyte bằng all-MiniLM-L6-v2. Ký hiệu T0 là tên tham chiếu.

## Chạy trên máy

Mở PowerShell hoặc Terminal trong thư mục vừa giải nén và chạy lần lượt.

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Streamlit mở dashboard trong trình duyệt. Chọn 2D hoặc 3D ở tab Tổng quan. Đồ thị 3D có thể xoay và thu phóng. Nút hình máy ảnh trên đồ thị lưu biểu đồ thành PNG.

Tab Dữ liệu Taubyte có ảnh minh chứng và đủ 384 phần tử cho từng tên. Tab Công thức và kết quả có phép thay số, độ dài vector, cosine, tọa độ PCA và nút tải CSV. Kết quả đối chiếu với báo cáo là Vũ Thị Hà Nhi đứng đầu, cosine 0,4881.
