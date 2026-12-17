"""Dashboard Streamlit cho Phần I của báo cáo vector embedding."""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis import CODES, NAMES, REFERENCE, cosine_similarity, load_embeddings, principal_components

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


def pca_chart(coords, ratios, scores, winner, mode):
    three_d = mode == "3D"
    labels = [f"T{i}" for i in range(len(NAMES))]
    axes = [f"PC{i + 1} · {number(ratio * 100, 1)}%" for i, ratio in enumerate(ratios)]
    fig = go.Figure()
    if three_d:
        for i in range(1, len(coords)):
            x, y, z = coords[[0, i]].T
            fig.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="lines", showlegend=False, hoverinfo="skip",
                line={"color": COLORS[i], "width": 7 if i == winner else 4,
                      "dash": "solid" if i == winner else "dash"},
            ))
    for i, label in enumerate(labels):
        x, y, z = coords[i]
        color = COLORS[i]
        tooltip = f"<b>{escape(NAMES[i])}</b><br>PC1: {number(x)}<br>PC2: {number(y)}"
        if three_d:
            tooltip += f"<br>PC3: {number(z)}"
        tooltip += "<br>Tên tham chiếu" if i == 0 else f"<br>Cosine 384 chiều: {number(scores[i - 1])}"
        shared = {
            "mode": "markers+text", "name": label, "text": [label],
            "textposition": "top center", "textfont": {"color": color, "size": 14},
            "hovertemplate": tooltip + "<extra></extra>", "showlegend": False,
            "marker": {"symbol": "diamond" if i == 0 else "circle", "size": 8 if three_d else 12,
                       "color": color, "line": {"color": "white", "width": 1}},
        }
        if three_d:
            fig.add_trace(go.Scatter3d(x=[x], y=[y], z=[z], **shared))
        else:
            fig.add_trace(go.Scatter(x=[x], y=[y], **shared))
    fig.update_layout(
        height=420, margin={"l": 12 if three_d else 46, "r": 16, "t": 12, "b": 44},
        paper_bgcolor="#ffffff", plot_bgcolor="#f6f8fb",
        font={"family": "Arial, sans-serif", "color": "#1e354e", "size": 12},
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
def get_results():
    matrix = load_embeddings(ROOT / "embedding_vectors.json")
    dots, norms, scores = cosine_similarity(matrix)
    coords, ratios = principal_components(matrix)
    return matrix, dots, norms, scores, coords, ratios


matrix, dots, norms, scores, coords, ratios = get_results()
ranking = np.argsort(-scores, kind="stable")
winner = int(ranking[0]) + 1
rank_table = pd.DataFrame([
    {
        "Hạng": rank, "Ký hiệu": CODES[i + 1], "Họ và tên": NAMES[i + 1],
        "Tích vô hướng": dots[i], "Độ dài T0": norms[0],
        "Độ dài đối chiếu": norms[i + 1], "Cosine": scores[i],
    }
    for rank, i in enumerate(ranking, start=1)
])
coordinates = pd.DataFrame(coords, columns=["PC1", "PC2", "PC3"])
coordinates.insert(0, "Họ và tên", NAMES)
coordinates.insert(0, "Ký hiệu", CODES)
st.markdown(
    f"""<div class="hero">
    <div class="eyebrow">Phần I · Phân tích dữ liệu tài chính quy mô lớn</div>
    <h1>Vector embedding và PCA</h1>
    <p>So sánh ba họ tên với <strong>{escape(REFERENCE)}</strong>.</p>
    </div>""",
    unsafe_allow_html=True,
)
for box, (label, value) in zip(st.columns(4), (
    ("Họ tên khảo sát", str(len(NAMES))),
    ("Số chiều mỗi vector", str(matrix.shape[1])),
    ("Cosine cao nhất", number(scores[winner - 1])),
    ("Phương sai giữ lại trong PCA 2D", f"{number(ratios[:2].sum() * 100, 1)}%"),
)):
    box.metric(label, value)

view, data, calculations = st.tabs(["Tổng quan", "Dữ liệu Taubyte", "Công thức và kết quả"])

with view:
    left, right = st.columns([1.85, 1], gap="large")
    with left:
        st.subheader("Không gian PCA")
        mode = st.segmented_control("Số chiều hiển thị", ["2D", "3D"], default="3D",
                                    selection_mode="single", label_visibility="collapsed")
        mode = mode or "3D"
        st.plotly_chart(pca_chart(coords, ratios, scores, winner, mode),
                        key=f"pca_{mode}", config=PLOT_CONFIG, width="stretch")
        if mode == "3D":
            st.caption("Kéo để xoay, cuộn để thu phóng. Nét cam liền đánh dấu cặp có cosine cao nhất trên vector gốc.")
        else:
            st.caption("Hai trục PC1 và PC2 dùng cùng kết quả PCA của hình 3D.")
    with right:
        st.subheader("Xếp hạng cosine")
        st.caption("Tính trên 384 chiều · thứ tự giảm dần")
        items = []
        for row in rank_table.to_dict("records"):
            name, code = escape(row["Họ và tên"]), row["Ký hiệu"]
            rank, score = row["Hạng"], number(row["Cosine"])
            highlight = " lead" if rank == 1 else ""
            items.append(f'<div class="rank-row{highlight}"><div class="rank-place">{rank}</div>'
                         f'<div class="rank-name">{name}<div class="rank-code">{code}</div></div>'
                         f'<div class="rank-score">{score}</div></div>')
        st.markdown('<div class="ranking">' + "".join(items) + '</div>', unsafe_allow_html=True)
        st.success(f"**{NAMES[winner]}** có vector tương đồng nhất với tên tham chiếu.")
        st.markdown("#### Phương sai giải thích")
        for i, ratio in enumerate(ratios, start=1):
            st.progress(float(ratio), text=f"PC{i} · {number(100 * ratio, 1)}%")

with data:
    st.subheader("Vector gốc và minh chứng Taubyte")
    selected = st.selectbox("Chọn họ tên", range(len(NAMES)), format_func=lambda i: f"{CODES[i]} · {NAMES[i]}")
    left, right = st.columns([1.45, 1], gap="medium")
    with left:
        st.image(str(ROOT / "assets" / f"taubyte_{CODES[selected]}.webp"),
                 caption=f"Ảnh Taubyte · {NAMES[selected]}", width="stretch")
    with right:
        st.markdown("#### Giá trị vector")
        st.caption("Mô hình all-MiniLM-L6-v2 · 384 chiều")
        values = pd.DataFrame({"Vị trí": np.arange(1, 385), "Giá trị": matrix[selected]})
        st.dataframe(values, hide_index=True, height=290, width="stretch",
                     column_config={"Giá trị": st.column_config.NumberColumn(format="%.8f")})
    st.markdown("#### Bốn phần tử đầu")
    preview = pd.DataFrame({"Ký hiệu": CODES, "Họ và tên": NAMES,
                            "Vector": ["[" + ", ".join(f"{x:.6f}" for x in row[:4]) + "]" for row in matrix]})
    st.dataframe(preview, hide_index=True, width="stretch")
    st.download_button("Tải bốn vector gốc", data=(ROOT / "embedding_vectors.json").read_bytes(),
                       file_name="embedding_vectors.json", mime="application/json")

with calculations:
    st.subheader("Độ tương đồng cosine")
    st.latex(r"operatorname{cosim}(A,B)=rac{Acdot B}{|A||B|}="
             r"rac{sum_{j=1}^{384}A_jB_j}{sqrt{sum_{j=1}^{384}A_j^2}sqrt{sum_{j=1}^{384}B_j^2}}")
    pair = st.selectbox("Xem phép thay số cho cặp với T0", range(1, len(NAMES)),
                        index=winner - 1, format_func=lambda i: f"{CODES[i]} · {NAMES[i]}")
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
    st.markdown("Tính trung bình từng cột, trừ trung bình khỏi dữ liệu rồi dùng SVD để tìm các trục PCA. Chiếu bốn vector đã đưa về tâm lên PC1, PC2 và PC3.")
    st.latex(r"X_c=X-mu,qquad X_c=USigma V^	op,qquad Z=X_c V_{1:3}")
    st.dataframe(coordinates.round(6), hide_index=True, width="stretch")
    st.caption(f"PC1 + PC2 giữ lại {number(100 * ratios[:2].sum(), 1)}% phương sai. "
               f"PC1 + PC2 + PC3 giữ lại {number(100 * ratios.sum(), 1)}%.")
    st.download_button("Tải bảng tọa độ PCA", coordinates.to_csv(index=False).encode("utf-8-sig"),
                       "toa_do_PCA.csv", "text/csv")
