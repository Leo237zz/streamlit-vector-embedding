"""Local typography and dashboard shell in the doFiin visual style."""
from base64 import b64encode
from functools import lru_cache
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).parent / 'assets'


@lru_cache(maxsize=1)
def font_faces():
    ranges = {
        'latin': 'U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+2000-206F,U+20AC,U+2122,U+2191,U+2193,U+2212,U+2215,U+FEFF,U+FFFD',
        'vietnamese': 'U+0102-0103,U+0110-0111,U+0128-0129,U+0168-0169,U+01A0-01A1,U+01AF-01B0,U+0300-0301,U+0303-0304,U+0308-0309,U+0323,U+0329,U+1EA0-1EF9,U+20AB',
    }
    faces = []
    for family, weights in [('geist', [400, 500, 600]), ('space-grotesk', [600])]:
        for weight in weights:
            for subset, unicode_range in ranges.items():
                data = b64encode((ASSETS/'fonts'/f'{family}-{subset}-{weight}-normal.woff2').read_bytes()).decode()
                faces.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;font-display:swap;src:url(data:font/woff2;base64,{data}) format('woff2');unicode-range:{unicode_range};}}")
    return ''.join(faces)


def apply_theme():
    st.html('<style>'+font_faces()+(ASSETS/'styles.css').read_text()+'</style>')


def brand(compact=False):
    return f'<div class="fin-brand{" fin-compact" if compact else ""}"><span class="fin-mark" aria-hidden="true"><i></i><i></i><i></i></span><span class="fin-brand-name">Vector PCA</span></div>'


PAGES = ['Tổng quan', 'Dữ liệu vector', 'Công thức và kết quả']


def navigate(page):
    st.session_state['dashboard-page'] = page


def toggle_sidebar():
    st.session_state['sidebar-compact'] = not st.session_state.get('sidebar-compact', False)


def render_shell():
    apply_theme()
    page = st.session_state.setdefault('dashboard-page', PAGES[0])
    compact = st.session_state.get('sidebar-compact', False)
    with st.sidebar:
        with st.container(key='sidebar-toggle'):
            st.button('Mở rộng thanh bên' if compact else 'Thu gọn thanh bên',
                      key='toggle-sidebar', on_click=toggle_sidebar, width='stretch',
                      icon=':material/keyboard_double_arrow_right:' if compact else ':material/keyboard_double_arrow_left:')
        st.html(brand(compact))
        st.html('<div class="fin-sidebar-label">KHÔNG GIAN PHÂN TÍCH</div>')
        with st.container(key='sidebar-navigation'):
            for i, (title, icon) in enumerate(zip(PAGES, ['scatter_plot', 'data_array', 'functions'])):
                st.button(title, icon=f':material/{icon}:', key=f'nav-{i}',
                          type='primary' if page == title else 'secondary',
                          on_click=navigate, args=(title,), help=title, width='stretch')
        with st.container(key='sidebar-settings'):
            st.divider()
            source = st.radio('Nguồn dữ liệu', ['Dữ liệu báo cáo', 'Danh sách tùy chỉnh'], index=1, key='source-mode')
            st.caption('Bốn vector gốc và ảnh minh chứng Taubyte.' if source == 'Dữ liệu báo cáo'
                       else 'Mô hình all-MiniLM-L6-v2 · ONNX · Chạy trên máy.')
            with st.expander('Cách đọc kết quả', icon=':material/info:'):
                st.caption('Cosine tính trên đủ 384 chiều. PCA dùng chung hệ trục cho hình 2D và 3D; khoảng cách trên hình không thay thế cosine gốc.')
                st.caption('Nhập tên, tải TXT/CSV/XLSX hoặc kết hợp cả hai ở chế độ Danh sách tùy chỉnh.')
    st.html('<div class="fin-masthead"><div class="fin-masthead-left">'+brand()+
            '<span class="fin-divider"></span><span class="fin-workspace">Không gian embedding</span></div>'+
            '<span class="fin-status"><i></i>384 chiều · Cosine · PCA</span></div>')
    return page, source


def remember(key):
    st.session_state.setdefault('view-preferences', {})[key] = st.session_state[key]


def restore(key, default):
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get('view-preferences', {}).get(key, default)
