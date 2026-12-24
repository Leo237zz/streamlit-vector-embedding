"""Ensure the redesigned navigation retains the existing analysis workflows."""
import json
import unittest
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from analysis import NAMES, load_embeddings, cosine_similarity

ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def setUp(self):
        st.cache_resource.clear()
        def declare_component(*args, **kwargs):
            def browser_component(request_id, names, **options):
                from embedding_model import NameEmbedder
                try:
                    vectors = NameEmbedder().encode(tuple(names))
                    return {'request_id': request_id, 'vectors': np.asarray(vectors).tolist()}
                except Exception as exc:
                    return {'request_id': request_id, 'error': str(exc)}
            return browser_component
        patcher = patch('streamlit.components.v1.declare_component', side_effect=declare_component)
        patcher.start()
        self.addCleanup(patcher.stop)

    def app(self):
        app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=30).run()
        self.assertFalse(app.exception)
        app.radio(key='source-mode').set_value('Dữ liệu báo cáo').run()
        return app

    def navigate(self, app, index):
        app.button(key=f'nav-{index}').click().run()
        self.assertFalse(app.exception)

    def test_report_all_pages_and_exports(self):
        app = self.app()
        matrix = load_embeddings(ROOT/'embedding_vectors.json')
        scores = cosine_similarity(matrix)[2]
        metric = next(m for m in app.metric if m.label == 'Cosine cao nhất')
        self.assertEqual(metric.value, f'{max(scores):.4f}'.replace('.',','))
        self.assertEqual(len(app.get('plotly_chart')), 1)
        self.navigate(app,1)
        self.assertEqual(len(app.dataframe[0].value),384)
        self.assertTrue(any(b.label=='Tải toàn bộ vector' for b in app.get('download_button')))
        app.selectbox(key='vector_True').set_value(2).run()
        self.navigate(app,2)
        labels = [b.label for b in app.get('download_button')]
        self.assertIn('Tải bảng cosine',labels)
        self.assertIn('Tải bảng tọa độ PCA',labels)
        self.assertEqual(len(app.dataframe[0].value),len(NAMES)-1)
        self.navigate(app,1)
        self.assertEqual(app.selectbox(key='vector_True').value,2)

    def test_chart_mode_and_links_survive_navigation_and_compact_sidebar(self):
        app=self.app()
        app.button_group(key='pca-mode').set_value('2D').run()
        app.toggle(key='links_2D_True').set_value(True).run()
        app.button(key='toggle-sidebar').click().run()
        self.assertTrue(app.session_state['sidebar-compact'])
        self.navigate(app,1)
        self.navigate(app,0)
        self.assertEqual(app.button_group(key='pca-mode').value,'2D')
        self.assertTrue(app.toggle(key='links_2D_True').value)
        fig=json.loads(app.get('plotly_chart')[0].proto.spec)
        self.assertTrue(all(trace['type']=='scatter' for trace in fig['data']))

    def test_custom_form_combines_typed_names_and_uploads_for_all_formats(self):
        matrix=load_embeddings(ROOT/'embedding_vectors.json')[:3]
        csv='Name\nBeta Name\nAlpha Name\n'.encode()
        xlsx=BytesIO()
        pd.DataFrame({'Họ và tên':['Beta Name','Alpha Name']}).to_excel(xlsx,index=False)
        fixtures=[('names.txt',b'Beta Name\nAlpha Name'),('names.csv',csv),('names.xlsx',xlsx.getvalue())]
        for name, raw in fixtures:
            with self.subTest(filename=name):
                st.cache_resource.clear()
                model=SimpleNamespace(encode=lambda names: matrix if len(names)==3 else (_ for _ in ()).throw(AssertionError(names)))
                with patch('embedding_model.NameEmbedder',return_value=model),patch('streamlit.file_uploader',return_value=SimpleNamespace(name=name,getvalue=lambda:raw)):
                    app=self.app()
                    app.radio(key='source-mode').set_value('Danh sách tùy chỉnh').run()
                    app.text_input[0].set_value('Reference Name')
                    app.text_area[0].set_value('Alpha Name')
                    next(b for b in app.button if b.label=='Phân tích danh sách').click().run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    names,result=app.session_state['custom_result']
                    self.assertEqual(names,('Reference Name','Alpha Name','Beta Name'))
                    np.testing.assert_array_equal(result,matrix)
                    self.navigate(app,1)
                    self.assertEqual(len(app.dataframe[0].value),384)
                    self.navigate(app,2)
                    self.assertEqual(len(app.dataframe[0].value),2)
                    self.navigate(app,0)
                    np.testing.assert_array_equal(app.session_state['custom_result'][1],matrix)
        st.cache_resource.clear()

    def test_reference_and_participants_recompute_and_keep_report_images_aligned(self):
        app = self.app()
        reference = next(w for w in app.selectbox if w.label == 'Đối tượng tham chiếu (T0)')
        reference.set_value(NAMES[2]).run()
        participants = app.multiselect[0]
        participants.set_value([NAMES[0], NAMES[3]]).run()
        self.assertFalse(app.exception)
        original = load_embeddings(ROOT/'embedding_vectors.json')
        selected = original[[2, 0, 3]]
        expected = max(cosine_similarity(selected)[2])
        self.assertEqual(next(m.value for m in app.metric if m.label == 'Cosine cao nhất'),
                         f'{expected:.4f}'.replace('.', ','))
        with patch('streamlit.image') as image, patch('streamlit.download_button') as download:
            self.navigate(app, 1)
            self.assertTrue(image.call_args.args[0].endswith('taubyte_T2.webp'))
            exported = json.loads(download.call_args.kwargs['data'])
            self.assertEqual(list(exported), [NAMES[2], NAMES[0], NAMES[3]])
            np.testing.assert_allclose(list(exported.values()), selected)
        self.navigate(app, 2)
        self.assertEqual(list(app.dataframe[0].value['Họ và tên']),
                         sorted([NAMES[0], NAMES[3]], key=lambda n: -cosine_similarity(selected)[2][[NAMES[0], NAMES[3]].index(n)]))
        self.navigate(app, 0)
        self.assertEqual(app.multiselect[0].value, [NAMES[0], NAMES[3]])
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get('plotly_chart')), 0)
        next(b for b in app.button if b.label == 'Chọn tất cả').click().run()
        self.assertEqual(len(app.multiselect[0].value), len(NAMES)-1)
        self.assertEqual(len(app.get('plotly_chart')), 1)

    def test_more_than_one_hundred_participants_are_not_truncated(self):
        names = tuple(f'Đối tượng {i}' for i in range(126))
        matrix = np.random.default_rng(42).normal(size=(126, 384))
        app = self.app()
        app.session_state['custom_result'] = (names, matrix)
        app.session_state['embedding-version'] = 'taubyte-browser-v1'
        app.radio(key='source-mode').set_value('Danh sách tùy chỉnh').run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.multiselect[0].value), 125)
        self.navigate(app, 2)
        self.assertEqual(len(app.dataframe[0].value), 125)
        self.assertEqual(len(app.dataframe[1].value), 126)

    def test_waits_for_matching_browser_result_and_handles_failure(self):
        response = {}
        def component(**kwargs):
            return response or None
        with patch('streamlit.components.v1.declare_component', return_value=component):
            app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=30).run()
            next(b for b in app.button if b.label == 'Phân tích danh sách').click().run()
            request = app.session_state['embedding-request']
            self.assertEqual(len(app.metric), 0)
            response.update(request_id='outdated', vectors=load_embeddings(ROOT/'embedding_vectors.json').tolist())
            app.run()
            self.assertEqual(len(app.metric), 0)
            response.update(request_id=request['id'], error='Không tải được mô hình')
            app.run()
            self.assertTrue(app.error)
            self.assertEqual(len(app.metric), 0)

    def test_default_screen_accepts_direct_input_without_switching_source(self):
        matrix = load_embeddings(ROOT/'embedding_vectors.json')[:3]
        with patch('embedding_model.NameEmbedder') as model:
            model.return_value.encode.return_value = matrix
            app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=30).run()
            self.assertEqual(app.radio(key='source-mode').value, 'Danh sách tùy chỉnh')
            self.assertEqual(len(app.text_input), 1)
            self.assertEqual(len(app.text_area), 1)
            self.assertEqual(app.text_input(key='reference-input').value, NAMES[0])
            self.assertEqual(app.text_area(key='participants-input').value.splitlines(), list(NAMES[1:]))
            app.text_input(key='reference-input').set_value('Sản phẩm A')
            app.text_area(key='participants-input').set_value('Sản phẩm B\nSản phẩm C')
            next(b for b in app.button if b.label == 'Phân tích danh sách').click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            model.return_value.encode.assert_called_once_with(('Sản phẩm A', 'Sản phẩm B', 'Sản phẩm C'))
            self.assertEqual(len(app.get('plotly_chart')), 1)

    def test_inputs_and_uploaded_file_survive_source_switch(self):
        uploaded = SimpleNamespace(name='names.txt', getvalue=lambda: b'Beta Name')
        app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=30).run()
        app.text_input(key='reference-input').set_value('Reference Name').run()
        app.text_area(key='participants-input').set_value('Alpha Name').run()
        with patch('streamlit.file_uploader', return_value=uploaded):
            app.run()
        app.radio(key='source-mode').set_value('Dữ liệu báo cáo').run()
        app.radio(key='source-mode').set_value('Danh sách tùy chỉnh').run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_input(key='reference-input').value, 'Reference Name')
        self.assertEqual(app.text_area(key='participants-input').value, 'Alpha Name')
        self.assertEqual(app.session_state['uploaded-draft'], ('names.txt', b'Beta Name'))
        matrix = load_embeddings(ROOT/'embedding_vectors.json')[:3]
        with patch('embedding_model.NameEmbedder') as model:
            model.return_value.encode.return_value = matrix
            next(b for b in app.button if b.label == 'Phân tích danh sách').click().run()
            model.return_value.encode.assert_called_once_with(('Reference Name', 'Alpha Name', 'Beta Name'))
        next(b for b in app.button if b.label == 'Bỏ tệp đã giữ').click().run()
        self.assertIsNone(app.session_state['uploaded-draft'])
        self.assertTrue(app.warning)

    def test_invalid_submission_hides_old_results_until_successful_retry(self):
        matrix = load_embeddings(ROOT/'embedding_vectors.json')
        with patch('embedding_model.NameEmbedder') as model:
            model.return_value.encode.return_value = matrix
            app = AppTest.from_file(str(ROOT/'app.py'), default_timeout=30).run()
            submit = lambda: next(b for b in app.button if b.label == 'Phân tích danh sách').click().run()
            submit()
            self.assertEqual(len(app.get('plotly_chart')), 1)
            app.text_input(key='reference-input').set_value('').run()
            self.assertTrue(app.warning)
            submit()
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            self.assertEqual(len(app.metric), 0)
            self.navigate(app, 2)
            self.assertTrue(app.error)
            self.assertEqual(len(app.get('download_button')), 0)
            app.text_input(key='reference-input').set_value(NAMES[0]).run()
            submit()
            self.assertFalse(app.error)
            self.assertFalse(app.warning)
            self.assertEqual(len(app.metric), 4)
            model.return_value.encode.side_effect = RuntimeError('Test model failure')
            submit()
            self.assertTrue(app.error)
            self.assertEqual(len(app.get('download_button')), 0)
