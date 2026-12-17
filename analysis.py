"""Tính toán trên dữ liệu vector gốc của Phần I."""
import json

import numpy as np

REFERENCE = "Nguyễn Thị Thúy Toàn"
COMPARISON_NAMES = ("Châu Tuấn Thành", "Vũ Thị Hà Nhi", "Hoàng Quang Huy")
NAMES = (REFERENCE, *COMPARISON_NAMES)
CODES = ("T0", "T1", "T2", "T3")


def load_embeddings(path):
    """Đọc vector gốc từ JSON xuất bằng Taubyte."""
    vectors = json.loads(path.read_text(encoding="utf-8"))
    if set(vectors) != set(NAMES):
        raise ValueError("Tệp JSON phải chứa đúng bốn họ tên trong báo cáo.")
    matrix = np.array([vectors[name] for name in NAMES], dtype=float)
    if matrix.shape != (4, 384) or not np.isfinite(matrix).all():
        raise ValueError("Cần bốn vector hữu hạn, mỗi vector đúng 384 chiều.")
    return matrix


def cosine_similarity(matrix):
    """Tính cosine giữa T0 và ba tên đối chiếu, trên đủ 384 chiều."""
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0):
        raise ValueError("Không thể tính cosine với vector có độ dài bằng 0.")
    dots = matrix[1:] @ matrix[0]
    scores = dots / (norms[0] * norms[1:])
    return dots, norms, scores


def principal_components(matrix):
    """PCA bằng SVD. Dùng cùng hệ trục cho cả hình 2D và 3D."""
    centered = matrix - matrix.mean(axis=0)
    _, singular_values, axes = np.linalg.svd(centered, full_matrices=False)
    if singular_values[0] == 0:
        raise ValueError("PCA yêu cầu ít nhất một chiều có phương sai.")
    axes = axes[:3].copy()
    # Quy ước dấu để đồ thị có cùng hướng trục với báo cáo.
    largest_loading = np.argmax(np.abs(axes), axis=1)
    axes *= np.sign(axes[np.arange(3), largest_loading])[:, None]
    coordinates = centered @ axes.T
    variance = singular_values[:3] ** 2 / np.sum(singular_values ** 2)
    return coordinates, variance
