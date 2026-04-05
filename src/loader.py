"""
loader.py — CSV 資料載入模組

負責從 CSV 檔案中讀取指定欄位的文本資料，
提供清楚的錯誤處理與資料驗證功能。
"""

import csv
from pathlib import Path


def load_csv(
    filepath: str | Path,
    content_column: str,
    encoding: str = "utf-8",
) -> list[str]:
    """從 CSV 檔案中載入指定欄位的文本資料。

    讀取 CSV 檔案，擷取 ``content_column`` 指定欄位的所有非空文本，
    回傳為字串列表。每個元素對應一篇文件（例如一篇道歉聲明）。

    Parameters
    ----------
    filepath : str | Path
        CSV 檔案的路徑。可為相對路徑或絕對路徑。
    content_column : str
        要擷取的欄位名稱（例如 ``"道歉內容"``）。
    encoding : str, optional
        CSV 檔案的編碼格式，預設為 ``"utf-8"``。

    Returns
    -------
    list[str]
        擷取到的非空文本列表。

    Raises
    ------
    FileNotFoundError
        當指定的 CSV 檔案不存在時。
    KeyError
        當指定的欄位名稱不存在於 CSV 標頭中時。
    ValueError
        當擷取到的文本列表為空時（所有資料皆為空值）。

    Examples
    --------
    >>> documents = load_csv("data/news.csv", "道歉內容")
    >>> len(documents)
    24
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"CSV 檔案不存在: {filepath}\n"
            f"請確認檔案路徑是否正確。"
        )

    documents: list[str] = []

    with open(filepath, mode="r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)

        # 驗證欄位名稱是否存在
        if reader.fieldnames is None:
            raise ValueError(f"CSV 檔案無法讀取標頭: {filepath}")

        if content_column not in reader.fieldnames:
            available = ", ".join(reader.fieldnames)
            raise KeyError(
                f"欄位 '{content_column}' 不存在於 CSV 中。\n"
                f"可用的欄位: {available}"
            )

        for row in reader:
            text = row[content_column]
            if text and text.strip():
                documents.append(text.strip())

    if not documents:
        raise ValueError(
            f"在欄位 '{content_column}' 中沒有找到任何非空文本資料。"
        )

    print(f"[loader] 成功載入 {len(documents)} 篇文件（來源: {filepath.name}）")
    return documents


def load_csv_grouped(
    filepath: str | Path,
    content_column: str,
    group_column: str,
    encoding: str = "utf-8",
) -> dict[str, list[str]]:
    """從 CSV 檔案中依分類欄位分組載入文本資料。

    讀取 CSV 檔案，依據 ``group_column`` 的值將文本分組，
    回傳以分類值為鍵、文本列表為值的字典。

    Parameters
    ----------
    filepath : str | Path
        CSV 檔案的路徑。
    content_column : str
        文本內容欄位名稱（例如 ``"道歉內容"``）。
    group_column : str
        分組依據欄位名稱（例如 ``"危機類型"``）。
    encoding : str, optional
        CSV 檔案編碼格式，預設為 ``"utf-8"``。

    Returns
    -------
    dict[str, list[str]]
        ``{分類值: [文本列表]}`` 的字典。
        例如: ``{"위반": ["文本1", "文本2"], "실수": ["文本3"]}``

    Raises
    ------
    FileNotFoundError
        當指定的 CSV 檔案不存在時。
    KeyError
        當 ``content_column`` 或 ``group_column`` 不存在於 CSV 中時。

    Examples
    --------
    >>> grouped = load_csv_grouped("data/news.csv", "道歉內容", "危機類型")
    >>> list(grouped.keys())
    ['위반', '실수', '팬덤 관계']
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"CSV 檔案不存在: {filepath}")

    grouped: dict[str, list[str]] = {}

    with open(filepath, mode="r", encoding=encoding, newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError(f"CSV 檔案無法讀取標頭: {filepath}")

        for col in [content_column, group_column]:
            if col not in reader.fieldnames:
                available = ", ".join(reader.fieldnames)
                raise KeyError(
                    f"欄位 '{col}' 不存在於 CSV 中。\n"
                    f"可用的欄位: {available}"
                )

        for row in reader:
            text = row[content_column]
            group = row[group_column]

            if not text or not text.strip():
                continue
            if not group or not group.strip():
                continue

            group = group.strip()
            if group not in grouped:
                grouped[group] = []
            grouped[group].append(text.strip())

    print(f"[loader] 依 '{group_column}' 分組載入完成:")
    for grp, docs in grouped.items():
        print(f"  - {grp}: {len(docs)} 篇")

    return grouped
