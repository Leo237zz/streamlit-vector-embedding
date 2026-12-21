"""Dashboard Streamlit cho Phần I của báo cáo vector embedding."""
import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import NAMES, REFERENCE, cosine_similarity, load_embeddings, principal_components
from name_inputs import combine_names, read_names

ROOT = Path(__file__).resolve().parent
COLORS = ("#20385B", "#3972D2", "#DC5D26", "#00866E")
PLOT_CONFIG = {"displaylogo": False, "toImageButtonOptions": {"scale": 3}}
st.set_page_config(page_title="Vector embedding và PCA", page_icon="⟡", layout="wide")

st.markdown(
    """
    <style>
    .stMainBlockContainer {max-width: 1440px; padding-top: 2rem; padding-bottom: 2.5rem;}
    .hero {position:relative; overflow:hidden; background:linear-gradient(113deg,#14243d,#183e50 72%,#146b67);
           color:white; padding:28px 32px; border-radius:20px; margin-bottom:16px;}
    .hero::after {content:""; position:absolute; width:220px; height:220px; border:1px solid #ffffff35;
                 box-shadow:0 0 0 28px #ffffff0d,0 0 0 56px #ffffff08; border-radius:50%;
                 right:36px; top:-87px; pointer-events:none;}
    .hero .eyebrow {font-size:.73rem; letter-spacing:.12em; text-transform:uppercase;
                            color:#b5eee2; font-weight:750; margin:0 0 7px;}
    .hero h1 {color:white; margin:0; font-size:clamp(1.7rem, 3.4vw, 2.6rem); letter-spacing:-.035em;
              padding:0; line-height:1.15; position:relative; z-index:1;}
    .hero p {margin:8px 0 0; color:#e3eeff; position:relative; z-index:1;}
    div[data-testid="stMetric"] {background:#f2f6f8; border:1px solid #e3ebee; padding:13px 16px;
                                 border-radius:14px; min-height:95px;}
    div[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums; font-weight:730;}
    .ranking {padding-top:4px;}
    .rank-row {display:grid; grid-template-columns: 2rem 1fr auto; align-items:center; gap:10px; 
               border:1px solid #e2e9f0; padding:10px; border-radius:12px; margin-bottom:8px;}
    .rank-row.lead {background:#fff5ee; border-color:#f4d8c7;}
    .rank-place {display:grid; place-items:center; height:27px; width:27px; border-radius:8px;
                 background:#ecf1f6; font-weight:720; color:#284460;}
    .lead .rank-place {background:#f8dccb;color:#873813;}
    .rank-name {font-weight:680; line-height:1.2;}
    .rank-code {font-size:.75rem;color:#52647c;}
    .rank-score {font-variant-numeric:tabular-nums; font-weight:750; color:#183650;}
    @media(max-width: 700px) {.hero {padding:20px;} .hero::after {right:-100px;}}
    </style>
    """,
    unsafe_allow_html=True,
)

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
        paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fb",
        font={"family": "Arial, sans-serif", "color": "#1e354e", "size": 12},
        legend={"orientation": "h", "y": 1.02, "x": 0, "font": {"size": 10}},
    )
    if three_d:
        scene_axes = {
            direction: {"title": title, "backgroundcolor": "#f2f6fa", "gridcolor": "#d6e3ee",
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


st.markdown(
    """<div class="hero">
    <div class="eyebrow">Phần I · Phân tích dữ liệu tài chính quy mô lớn</div>
    <h1>Vector embedding và PCA</h1>
    <p>So sánh họ tên bằng cosine và khám phá tọa độ PCA tương tác.</p>
    </div>""", unsafe_allow_html=True,
)
source_mode = st.radio("Nguồn dữ liệu", ["Dữ liệu báo cáo", "Danh sách tùy chỉnh"], horizontal=True)
is_demo = source_mode == "Dữ liệu báo cáo"
if is_demo:
    names, matrix = NAMES, get_demo_matrix()
else:
    with st.form("custom_names"):
        left, right = st.columns([1, 1.35])
        with left:
            reference_input = st.text_input("Tên tham chiếu (T0)", placeholder="Ví dụ: Nguyễn Hoài An")
            uploaded_file = st.file_uploader("Tải danh sách đối chiếu", type=["csv", "xlsx", "txt"],
                                             help="Tệp một cột hoặc có cột Họ và tên, Họ tên hay Name.")
        with right:
            typed_names = st.text_area("Nhập tên đối chiếu", placeholder="Mỗi họ tên một dòng",
                                       height=115)
        st.caption("Có thể nhập tên, tải tệp hoặc kết hợp cả hai. Lần đầu phân tích sẽ tải mô hình embedding.")
        submitted = st.form_submit_button("Phân tích danh sách", type="primary")
    if submitted:
        try:
            file_names = read_names(uploaded_file.name, uploaded_file.getvalue()) if uploaded_file else []
            candidate_names = combine_names(reference_input, typed_names, file_names)
        except Exception as exc:
            st.error(f"Kiểm tra lại danh sách họ tên. {exc}")
        else:
            try:
                with st.spinner("Đang tạo vector 384 chiều và tính PCA…"):
                    candidate_matrix = get_model().encode(candidate_names)
            except Exception as exc:
                st.error(f"Chưa tạo được vector. Hãy kiểm tra kết nối khi tải mô hình từ Hugging Face rồi thử lại. Chi tiết: {exc}")
            else:
                st.session_state["custom_result"] = (candidate_names, candidate_matrix)
    if "custom_result" not in st.session_state:
        st.info("Nhập tên tham chiếu và ít nhất một tên đối chiếu để xem kết quả.")
        st.stop()
    names, matrix = st.session_state["custom_result"]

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

view, data, calculations = st.tabs(["Tổng quan", "Dữ liệu vector", "Công thức và kết quả"])

with view:
    left, right = st.columns([1.85, 1], gap="large")
    with left:
        st.subheader("Không gian PCA")
        mode = st.segmented_control("Số chiều hiển thị", ["2D", "3D"], default="3D",
                                    selection_mode="single", label_visibility="collapsed")
        mode = mode or "3D"
        show_links = st.toggle("Nối các điểm với T0", value=mode == "3D" and len(names) <= 20, key=f"links_{mode}_{is_demo}")
        st.plotly_chart(pca_chart(names, coords, ratios, scores, winner, mode, show_links),
                        key=f"pca_{mode}", config=PLOT_CONFIG, width="stretch")
        if mode == "3D":
            st.caption("Kéo để xoay, cuộn để thu phóng. Nét cam liền đánh dấu cặp có cosine cao nhất trên vector gốc.")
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
            st.caption("Xem bảng xếp hạng đầy đủ ở tab Công thức và kết quả.")
        st.success(f"**{escape(names[winner])}** có vector tương đồng nhất với tên tham chiếu.")
        st.markdown("#### Phương sai giải thích")
        for i, ratio in enumerate(ratios, start=1):
            st.progress(float(ratio), text=f"PC{i} · {number(100 * ratio, 1)}%")

with data:
    st.subheader("Vector 384 chiều")
    selected = st.selectbox("Chọn họ tên", range(len(names)),
                            format_func=lambda i: f"{codes[i]} · {names[i]}", key=f"vector_{is_demo}")
    values = pd.DataFrame({"Vị trí": np.arange(1, 385), "Giá trị": matrix[selected]})
    if is_demo:
        left, right = st.columns([1.45, 1], gap="medium")
        with left:
            st.image(str(ROOT / "assets" / f"taubyte_{codes[selected]}.webp"),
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
    if is_demo:
        raw_vectors = (ROOT / "embedding_vectors.json").read_bytes()
    else:
        raw_vectors = json.dumps(dict(zip(names, matrix.tolist())), ensure_ascii=False, indent=2).encode()
    st.download_button("Tải toàn bộ vector", data=raw_vectors,
                       file_name="embedding_vectors.json", mime="application/json")

with calculations:
    st.subheader("Độ tương đồng cosine")
    st.latex(r"operatorname{cosim}(A,B)=rac{Acdot B}{|A||B|}="
             r"rac{sum_{j=1}^{384}A_jB_j}{sqrt{sum_{j=1}^{384}A_j^2}sqrt{sum_{j=1}^{384}B_j^2}}")
    pair = st.selectbox("Xem phép thay số cho cặp với T0", range(1, len(names)),
                        index=winner - 1, format_func=lambda i: f"{codes[i]} · {names[i]}",
                        key=f"pair_{is_demo}_{len(names)}")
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
    st.latex(r"X_c=X-mu,qquad X_c=USigma V^	op,qquad Z=X_c V_{1:3}")
    st.dataframe(coordinates.round(6), hide_index=True, width="stretch")
    st.caption(f"PC1 + PC2 giữ lại {number(100 * ratios[:2].sum(), 1)}% phương sai. "
               f"PC1 + PC2 + PC3 giữ lại {number(100 * ratios.sum(), 1)}%.")
    st.download_button("Tải bảng tọa độ PCA", coordinates.to_csv(index=False).encode("utf-8-sig"),
                       "toa_do_PCA.csv", "text/csv")
