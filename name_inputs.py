"""Đọc và chuẩn hóa họ tên từ biểu mẫu hoặc tệp danh sách."""
import csv
from io import BytesIO, StringIO
from pathlib import Path
import re
import unicodedata

import pandas as pd


def clean_name(value):
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


def header_key(value):
    text = unicodedata.normalize("NFD", clean_name(value).casefold())
    return "".join(c for c in text if not unicodedata.combining(c) and c.isalnum())


NAME_HEADERS = {"hovaten", "hoten", "ten", "name", "fullname", "studentname", "hotensinhvien"}


def decode_text(raw):
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeError:
            pass
    raise ValueError("Hãy lưu tệp CSV hoặc TXT với mã hóa UTF-8.")


def read_names(filename, raw):
    suffix = Path(filename).suffix.lower()
    if suffix == ".txt":
        rows = [[line] for line in decode_text(raw).splitlines()]
    elif suffix == ".csv":
        text = decode_text(raw)
        if not text.strip():
            return []
        try:
            dialect = csv.Sniffer().sniff(text[:5000], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = list(csv.reader(StringIO(text), dialect))
    elif suffix == ".xlsx":
        rows = pd.read_excel(
            BytesIO(raw), sheet_name=0, header=None, dtype=str, keep_default_na=False,
        ).values.tolist()
    else:
        raise ValueError("Vui lòng tải tệp CSV, XLSX hoặc TXT.")

    rows = [row for row in rows if any(clean_name(cell) for cell in row)]
    if not rows:
        return []
    name_columns = [i for i, cell in enumerate(rows[0]) if header_key(cell) in NAME_HEADERS]
    if name_columns:
        column = name_columns[0]
        rows = rows[1:]
    elif max(map(len, rows)) == 1:
        column = 0
    else:
        raise ValueError("Tệp nhiều cột cần có tiêu đề cột Họ và tên, Họ tên hoặc Name ở dòng đầu.")
    return [clean_name(row[column]) for row in rows if column < len(row)]


def combine_names(reference, typed, uploaded):
    reference = clean_name(reference)
    if not reference:
        raise ValueError("Hãy nhập tên tham chiếu.")
    names = [reference]
    seen = {reference.casefold()}
    for value in [*re.split(r"[,;\n]+", typed), *uploaded]:
        name = clean_name(value)
        key = name.casefold()
        if key and key not in seen:
            names.append(name)
            seen.add(key)
    if len(names) < 2:
        raise ValueError("Hãy nhập hoặc tải lên ít nhất một tên đối chiếu khác tên tham chiếu.")
    return tuple(names)
