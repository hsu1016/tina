"""
preprocessor.py — 文本前處理模組

負責清理韓文文本中的雜訊，包含 URL、HTML 標籤、
特殊符號等，保留純韓文與必要空白以供後續分析使用。
"""

import re


def clean_text(text: str) -> str:
    """清理單篇文本中的雜訊。

    依序執行以下清理步驟：
    1. 移除 URL（http/https/www 開頭的連結）
    2. 移除 email 地址
    3. 移除 HTML 標籤
    4. 移除英數字（保留韓文）
    5. 移除特殊符號與標點（保留韓文字元與空白）
    6. 移除多餘空白

    Parameters
    ----------
    text : str
        原始文本字串。

    Returns
    -------
    str
        清理後的純韓文文本。

    Examples
    --------
    >>> clean_text("안녕하세요! https://example.com 에서 확인하세요.")
    '안녕하세요 에서 확인하세요'
    """
    # 移除 URL
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # 移除 email
    text = re.sub(r"\S+@\S+\.\S+", "", text)

    # 移除 HTML 標籤
    text = re.sub(r"<[^>]+>", "", text)

    # 移除英數字
    text = re.sub(r"[a-zA-Z0-9]+", "", text)

    # 只保留韓文字元（가-힣）、韓文字母（ㄱ-ㅎㅏ-ㅣ）與空白
    text = re.sub(r"[^가-힣ㄱ-ㅎㅏ-ㅣ\s]", "", text)

    # 移除多餘空白
    text = re.sub(r"\s+", " ", text).strip()

    return text


def preprocess_corpus(documents: list[str]) -> list[str]:
    """批次清理整個文本集合。

    對每篇文件呼叫 :func:`clean_text` 進行清理，
    並過濾掉清理後為空的文件。

    Parameters
    ----------
    documents : list[str]
        原始文本列表，每個元素為一篇文件。

    Returns
    -------
    list[str]
        清理後的非空文本列表。

    Examples
    --------
    >>> corpus = ["안녕하세요! test123", "   ", "감사합니다."]
    >>> preprocess_corpus(corpus)
    ['안녕하세요', '감사합니다']
    """
    cleaned: list[str] = []

    for doc in documents:
        result = clean_text(doc)
        if result:
            cleaned.append(result)

    removed_count = len(documents) - len(cleaned)
    if removed_count > 0:
        print(f"[preprocessor] 清理後移除了 {removed_count} 篇空文件")

    print(f"[preprocessor] 前處理完成，共 {len(cleaned)} 篇文件")
    return cleaned
