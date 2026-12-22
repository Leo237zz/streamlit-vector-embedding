"""Dashboard Streamlit cho Phần I của báo cáo vector embedding."""
import json
from hashlib import sha256
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import NAMES, REFERENCE, cosine_similarity, load_embeddings, principal_components
from name_inputs import combine_names, read_names
from theme import render_shell, remember, restore

ROOT = Path(__file__).resolve().parent
COLORS = ("#142337", "#687FA6", "#C19845", "#3C7771")
PLOT_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"scale": 3}}
st.set_page_config(page_title="Vector embedding và PCA", page_icon="⟡", layout="wide")

page, source_mode = render_shell()


def number(value, digits=4):
    return f"{value:.{digits}f}".replace(".", ",")


def pca_chart(names, coords, ratios, scores, winner, mode, show_links):
    three_d = mode == "3D"
    labels = [f"T{i}" for i in range(len(names))]
    axes = [f"PC{i + 1} · {number(ratio * 100, 1)}%" for i, ratio in enumerate(ratios)]
    point_colors = [COLORS[0], *[COLORS[1] if i % 2 else COLORS[3] for i in range(1, len(names))]]
    point_colors[winner] = COLORS[2]
    fig = go.Figure()
    graph = go.Scatter3d if three_d else go.Scatter
    dimensions = 3 if three_d else 2

    def positions(rows):
        return dict(zip("xyz"[:dimensions], rows))

    if show_links:
        for color in dict.fromkeys(point_colors[1:]):
            coordinates = [[] for _ in range(dimensions)]
            for i, point in enumerate(coords[1:], start=1):
                if point_colors[i] == color:
                    for axis, values in enumerate(coordinates):
                        values.extend([coords[0, axis], point[axis], None])
            highlighted = color == COLORS[2]
            fig.add_trace(graph(
                **positions(coordinates), mode="lines", showlegend=False, hoverinfo="skip",
                line={"color": color, "width": 7 if highlighted and three_d else 3,
                      "dash": "solid" if highlighted else "dot"},
                opacity=0.8 if highlighted or len(names) < 20 else 0.3,
            ))

    for label, indices, symbol in (
        ("Tên tham chiếu", [0], "diamond"),
        ("Cosine cao nhất", [winner], "circle"),
        ("Tên đối chiếu", [i for i in range(1, len(names)) if i != winner], "circle"),
    ):
        if not indices:
            continue
        tooltip = []
        for i in indices:
            info = f"<b>{escape(names[i])}</b><br>{labels[i]} · PC1: {number(coords[i, 0])}<br>PC2: {number(coords[i, 1])}"
            if three_d:
                info += f"<br>PC3: {number(coords[i, 2])}"
            info += "<br>Tên tham chiếu" if i == 0 else f"<br>Cosine 384 chiều: {number(scores[i - 1])}"
            tooltip.append(info)
        show_labels = len(names) <= 18 or symbol == "diamond" or indices == [winner]
        fig.add_trace(graph(
            **positions(coords[indices, :dimensions].T),
            name=label, mode="markers+text" if show_labels else "markers",
            text=[labels[i] for i in indices], textposition="top center",
            textfont={"color": "#1e354e", "size": 13},
            customdata=tooltip, hovertemplate="%{customdata}<extra></extra>",
            marker={"symbol": symbol, "size": 7 if three_d else 11,
                    "color": [point_colors[i] for i in indices],
                    "line": {"color": "white", "width": 1}},
        ))
    fig.update_layout(
        height=435, margin={"l": 12 if three_d else 46, "r": 16, "t": 12, "b": 44},
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font={"family": "geist, sans-serif", "color": "#64748b", "size": 12},
        legend={"orientation": "h", "y": 1.02, "x": 0, "font": {"size": 10}},
    )
    if three_d:
        scene_axes = {
            direction: {"title": title, "backgroundcolor": "#f7f9fc", "gridcolor": "#e2e8f0",
                        "showbackground": True, "zerolinecolor": "#bbcddd"}
            for direction, title in zip(("xaxis", "yaxis", "zaxis"), axes)
        }
        fig.update_scenes(**scene_axes, aspectmode="cube", camera={"eye": {"x": 1.45, "y": -1.6, "z": 1.05}})
    else:
        fig.update_xaxes(title=axes[0], gridcolor="#dce6ed", zerolinecolor="#c8d5df")
        fig.update_yaxes(title=axes[1], gridcolor="#dce6ed", zerolinecolor="#c8d5df",
                         scaleanchor="x", scaleratio=1)
    return fig


@st.cache_data(show_spinner=False)
def get_demo_matrix():
    return load_embeddings(ROOT / "embedding_vectors.json")


@st.cache_resource(show_spinner=False)
def get_model():
    from embedding_model import NameEmbedder
    return NameEmbedder()


def remember_upload():
    uploaded = st.session_state.get('participants-upload')
    st.session_state['uploaded-draft'] = (uploaded.name, uploaded.getvalue()) if uploaded else None


st.title("Vector embedding và PCA" if page == "Tổng quan" else page)
st.caption("So sánh họ tên bằng cosine và khám phá tọa độ PCA tương tác."
           if page == "Tổng quan" else "Khám phá dữ liệu vector gốc và kết quả tính toán.")
is_demo = source_mode == "Dữ liệu báo cáo"
if is_demo:
    names, matrix = NAMES, get_demo_matrix()
else:
    restore('reference-input', REFERENCE)
    restore('participants-input', '\n'.join(NAMES[1:]))
    with st.container():
        st.subheader("Nhập đối tượng phân tích")
        with st.container(border=True):
            left, right = st.columns([1, 1.35])
            with left:
                reference_input = st.text_input("Nhập đối tượng tham chiếu (T0)",
                                                placeholder="Nhập tên hoặc nội dung cần so sánh", key="reference-input",
                                                on_change=remember, args=('reference-input',))
                uploaded_file = st.file_uploader("Tải danh sách đối chiếu", type=["csv", "xlsx", "txt"],
                                                 key='participants-upload', on_change=remember_upload,
                                                 help="Tệp một cột hoặc có cột Họ và tên, Họ tên hay Name.")
                if uploaded_file:
                    st.session_state['uploaded-draft'] = (uploaded_file.name, uploaded_file.getvalue())
                file_draft = st.session_state.get('uploaded-draft')
                if file_draft and not uploaded_file:
                    st.caption(f"Tệp đang giữ: {file_draft[0]}")
                    if st.button('Bỏ tệp đã giữ'):
                        st.session_state['uploaded-draft'] = None
                        st.rerun()
            with right:
                typed_names = st.text_area("Nhập các đối tượng tham gia",
                                           placeholder="Mỗi đối tượng một dòng · Không giới hạn số lượng",
                                           height=160, key="participants-input",
                                           on_change=remember, args=('participants-input',))
            st.caption("Nhập một đối tượng tham chiếu và các đối tượng tham gia, mỗi đối tượng một dòng. Có thể tải thêm danh sách TXT/CSV/XLSX. Không giới hạn số lượng; thời gian xử lý phụ thuộc máy.")
            submitted = st.button("Phân tích danh sách", type="primary")
    # Store independently of widget lifecycle when the source hides the input panel.
    remember('reference-input')
    remember('participants-input')
    draft_signature = sha256(reference_input.encode() + b'\0' + typed_names.encode() + b'\0' +
                             (file_draft[0].encode() + b'\0' + file_draft[1] if file_draft else b'')).hexdigest()
    if submitted:
        try:
            file_names = read_names(*file_draft) if file_draft else []
            candidate_names = combine_names(reference_input, typed_names, file_names)
        except Exception as exc:
            st.session_state['custom-error'] = f"Kiểm tra lại danh sách họ tên. {exc}"
        else:
            try:
                with st.spinner("Đang tạo vector 384 chiều và tính PCA…"):
                    candidate_matrix = get_model().encode(candidate_names)
            except Exception as exc:
                st.session_state['custom-error'] = f"Chưa tạo được vector. Hãy kiểm tra kết nối khi tải mô hình từ Hugging Face rồi thử lại. Chi tiết: {exc}"
            else:
                st.session_state["custom_result"] = (candidate_names, candidate_matrix)
                st.session_state['result-signature'] = draft_signature
                st.session_state.pop('custom-error', None)
    if st.session_state.get('custom-error'):
        st.error(st.session_state['custom-error'])
        st.info('Chưa có kết quả cho lần phân tích này. Sửa dữ liệu và bấm Phân tích danh sách để thử lại.')
        st.stop()
    if "custom_result" not in st.session_state:
        st.info("Nhập tên tham chiếu và ít nhất một tên đối chiếu để xem kết quả.")
        st.stop()
    names, matrix = st.session_state["custom_result"]
    if st.session_state.get('result-signature', draft_signature) != draft_signature:
        st.warning('Nội dung nhập đã thay đổi. Kết quả và các tệp xuất bên dưới thuộc lần phân tích thành công trước. Bấm Phân tích danh sách để cập nhật.')

catalog_names, catalog_matrix = names, matrix
selection_scope = sha256(json.dumps([is_demo, list(names)], ensure_ascii=False).encode()).hexdigest()[:16]
reference_key = f"reference-{selection_scope}"
participants_key = f"participants-{selection_scope}"


def select_all_participants():
    st.session_state[participants_key] = [name for name in catalog_names
                                          if name != st.session_state[reference_key]]


with st.expander("Tùy chọn lại trong danh sách đã phân tích", expanded=False):
    ref_column, participants_column = st.columns([1, 2])
    with ref_column:
        selected_reference = st.selectbox("Đối tượng tham chiếu (T0)", catalog_names,
                                          key=reference_key)
    available_participants = [name for name in catalog_names if name != selected_reference]
    # Keep the user's subset when changing reference; the reference cannot compare to itself.
    if participants_key in st.session_state:
        st.session_state[participants_key] = [name for name in st.session_state[participants_key]
                                              if name in available_participants]
    with participants_column:
        selected_participants = st.multiselect("Các đối tượng tham gia", available_participants,
                                               default=available_participants if participants_key not in st.session_state else None,
                                               key=participants_key,
                                               placeholder="Chọn một hoặc nhiều đối tượng")
        st.button("Chọn tất cả", key=f"all-{selection_scope}", on_click=select_all_participants,
                  icon=":material/done_all:")
    st.caption(f"Đã chọn {len(selected_participants)} / {len(available_participants)} đối tượng tham gia · Không giới hạn số lượng. Thay đổi lựa chọn sẽ tự cập nhật kết quả.")
if not selected_participants:
    st.info("Chọn ít nhất một đối tượng tham gia khác đối tượng tham chiếu để phân tích.")
    st.stop()
names = (selected_reference, *selected_participants)
catalog_indices = {name: i for i, name in enumerate(catalog_names)}
matrix = catalog_matrix[[catalog_indices[name] for name in names]]

reference = names[0]
codes = tuple(f"T{i}" for i in range(len(names)))
dots, norms, scores = cosine_similarity(matrix)
coords, ratios = principal_components(matrix)
st.caption(f"Tên tham chiếu · {reference}")
ranking = np.argsort(-scores, kind="stable")
winner = int(ranking[0]) + 1
rank_table = pd.DataFrame([
    {
        "Hạng": rank, "Ký hiệu": codes[i + 1], "Họ và tên": names[i + 1],
        "Tích vô hướng": dots[i], "Độ dài T0": norms[0],
        "Độ dài đối chiếu": norms[i + 1], "Cosine": scores[i],
    }
    for rank, i in enumerate(ranking, start=1)
])
coordinates = pd.DataFrame(coords, columns=["PC1", "PC2", "PC3"])
coordinates.insert(0, "Họ và tên", names)
coordinates.insert(0, "Ký hiệu", codes)
for box, (label, value) in zip(st.columns(4), (
    ("Họ tên khảo sát", str(len(names))),
    ("Số chiều mỗi vector", str(matrix.shape[1])),
    ("Cosine cao nhất", number(scores[winner - 1])),
    ("Phương sai giữ lại trong PCA 2D", f"{number(ratios[:2].sum() * 100, 1)}%"),
)):
    box.metric(label, value)

if page == "Tổng quan":
    left, right = st.columns([1.85, 1], gap="large")
    with left:
        st.subheader("Không gian PCA")
        restore("pca-mode", "3D")
        mode = st.segmented_control("Số chiều hiển thị", ["2D", "3D"], key="pca-mode",
                                    on_change=remember, args=("pca-mode",),
                                    selection_mode="single", label_visibility="collapsed")
        mode = mode or "3D"
        link_key = f"links_{mode}_{is_demo}"
        restore(link_key, mode == "3D" and len(names) <= 20)
        show_links = st.toggle("Nối các điểm với T0", key=link_key, on_change=remember, args=(link_key,))
        st.plotly_chart(pca_chart(names, coords, ratios, scores, winner, mode, show_links),
                        key=f"pca_{mode}", config=PLOT_CONFIG, width="stretch")
        if mode == "3D":
            st.caption("Kéo để xoay, cuộn để thu phóng. Nét vàng liền đánh dấu cặp có cosine cao nhất trên vector gốc.")
        else:
            st.caption("Hai trục PC1 và PC2 dùng cùng kết quả PCA của hình 3D.")
        if len(names) < 4:
            st.caption("Với ít hơn bốn tên, các trục PCA còn thiếu có tọa độ bằng 0.")
    with right:
        st.subheader("Xếp hạng cosine")
        st.caption("Tính trên 384 chiều · thứ tự giảm dần")
        items = []
        for row in rank_table.head(8).to_dict("records"):
            name, code = escape(row["Họ và tên"]), row["Ký hiệu"]
            rank, score = row["Hạng"], number(row["Cosine"])
            highlight = " lead" if rank == 1 else ""
            items.append(f'<div class="rank-row{highlight}"><div class="rank-place">{rank}</div>'
                         f'<div class="rank-name">{name}<div class="rank-code">{code}</div></div>'
                         f'<div class="rank-score">{score}</div></div>')
        st.markdown('<div class="ranking">' + "".join(items) + '</div>', unsafe_allow_html=True)
        if len(rank_table) > 8:
            st.caption("Xem bảng xếp hạng đầy đủ ở mục Công thức và kết quả.")
        st.success(f"**{escape(names[winner])}** có vector tương đồng nhất với tên tham chiếu.")
        st.markdown("#### Phương sai giải thích")
        for i, ratio in enumerate(ratios, start=1):
            st.progress(float(ratio), text=f"PC{i} · {number(100 * ratio, 1)}%")

elif page == "Dữ liệu vector":
    st.subheader("Vector 384 chiều")
    vector_key = f"vector_{is_demo}"
    restore(vector_key, 0)
    if st.session_state[vector_key] not in range(len(names)):
        st.session_state[vector_key] = 0
    selected = st.selectbox("Chọn họ tên", range(len(names)),
                            format_func=lambda i: f"{codes[i]} · {names[i]}", key=vector_key,
                            on_change=remember, args=(vector_key,))
    values = pd.DataFrame({"Vị trí": np.arange(1, 385), "Giá trị": matrix[selected]})
    if is_demo:
        left, right = st.columns([1.45, 1], gap="medium")
        with left:
            original_code = f"T{NAMES.index(names[selected])}"
            st.image(str(ROOT / "assets" / f"taubyte_{original_code}.webp"),
                     caption=f"Ảnh Taubyte · {names[selected]}", width="stretch")
    else:
        right = st.container()
        st.caption("Vector mới được tạo từ tên nhập vào bằng mô hình all-MiniLM-L6-v2.")
    with right:
        st.dataframe(values, hide_index=True, height=290, width="stretch",
                     column_config={"Giá trị": st.column_config.NumberColumn(format="%.8f")})
    st.markdown("#### Bốn phần tử đầu")
    preview = pd.DataFrame({"Ký hiệu": codes, "Họ và tên": names,
                            "Vector": ["[" + ", ".join(f"{x:.6f}" for x in row[:4]) + "]" for row in matrix]})
    st.dataframe(preview, hide_index=True, width="stretch")
    if is_demo and names == tuple(NAMES):
        raw_vectors = (ROOT / "embedding_vectors.json").read_bytes()
    else:
        raw_vectors = json.dumps(dict(zip(names, matrix.tolist())), ensure_ascii=False, indent=2).encode()
    st.download_button("Tải toàn bộ vector", data=raw_vectors,
                       file_name="embedding_vectors.json", mime="application/json")

elif page == "Công thức và kết quả":
    st.subheader("Độ tương đồng cosine")
    st.latex(r"\operatorname{cosim}(A,B)=\frac{A\cdot B}{\|A\|\|B\|}="
             r"\frac{\sum_{j=1}^{384}A_jB_j}{\sqrt{\sum_{j=1}^{384}A_j^2}\sqrt{\sum_{j=1}^{384}B_j^2}}")
    pair_key = f"pair_{is_demo}_{len(names)}"
    restore(pair_key, winner)
    pair = st.selectbox("Xem phép thay số cho cặp với T0", range(1, len(names)),
                        format_func=lambda i: f"{codes[i]} · {names[i]}", key=pair_key,
                        on_change=remember, args=(pair_key,))
    products = matrix[0] * matrix[pair]
    st.code(
        f"Tích vô hướng = {products[0]:.9f} + {products[1]:.9f} + {products[2]:.9f}"
        f" + ({products[3:].sum():.9f}) = {dots[pair - 1]:.9f}\n"
        f"Cosine = {dots[pair - 1]:.9f} / ({norms[0]:.9f} × {norms[pair]:.9f})"
        f" ≈ {scores[pair - 1]:.4f}",
        language=None,
    )
    st.caption("Số hạng trong ngoặc là tổng các tích từ vị trí 4 đến 384. Giá trị hiển thị được làm tròn.")
    decimal_columns = {name: st.column_config.NumberColumn(format="%.6f")
                       for name in rank_table.select_dtypes(include="float").columns}
    st.dataframe(rank_table, hide_index=True, width="stretch", column_config=decimal_columns)
    st.download_button("Tải bảng cosine", rank_table.to_csv(index=False).encode("utf-8-sig"),
                       "ket_qua_cosine.csv", "text/csv")
    st.subheader("Tọa độ và phương sai PCA")
    st.markdown("Tính trung bình từng cột, trừ trung bình khỏi dữ liệu rồi dùng SVD để tìm các trục PCA. Chiếu các vector đã đưa về tâm lên PC1, PC2 và PC3.")
    st.latex(r"X_c=X-\mu,\qquad X_c=U\Sigma V^\top,\qquad Z=X_c V_{1:3}")
    st.dataframe(coordinates.round(6), hide_index=True, width="stretch")
    st.caption(f"PC1 + PC2 giữ lại {number(100 * ratios[:2].sum(), 1)}% phương sai. "
               f"PC1 + PC2 + PC3 giữ lại {number(100 * ratios.sum(), 1)}%.")
    st.download_button("Tải bảng tọa độ PCA", coordinates.to_csv(index=False).encode("utf-8-sig"),
                       "toa_do_PCA.csv", "text/csv")
