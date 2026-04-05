"""
tfidf_analyzer.py — TF-IDF 分析模組

使用 scikit-learn 的 TfidfVectorizer 搭配自訂韓文名詞 tokenizer，
對語料庫進行 TF-IDF 分析並提取關鍵字。
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import spmatrix
from sklearn.feature_extraction.text import TfidfVectorizer


def build_tfidf_matrix(
    documents: list[str],
    tokenizer: Callable[[str], list[str]],
) -> tuple[spmatrix, NDArray[np.str_]]:
    """對語料庫建立 TF-IDF 矩陣。

    使用自訂的韓文名詞 tokenizer 取代預設的空白分詞，
    計算每篇文件中各名詞的 TF-IDF 分數。

    Parameters
    ----------
    documents : list[str]
        清理後的文本列表，每個元素為一篇文件。
    tokenizer : Callable[[str], list[str]]
        自訂的分詞函式，接受字串、回傳詞彙列表。
        通常由 :func:`noun_extractor.make_noun_tokenizer` 建立。

    Returns
    -------
    tuple[spmatrix, NDArray[np.str_]]
        - ``tfidf_matrix``：稀疏矩陣，形狀為 (文件數, 詞彙數)，
          每個值為該詞在該文件的 TF-IDF 分數。
        - ``feature_names``：與矩陣欄位對應的詞彙名稱陣列。

    Raises
    ------
    ValueError
        當語料庫為空或分詞後無任何有效詞彙時。

    Examples
    --------
    >>> matrix, names = build_tfidf_matrix(docs, my_tokenizer)
    >>> matrix.shape
    (24, 350)
    """
    if not documents:
        raise ValueError("語料庫為空，無法進行 TF-IDF 分析。")

    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer,
        token_pattern=None,  # 使用自訂 tokenizer 時必須設為 None
    )

    tfidf_matrix = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()

    print(
        f"[tfidf] TF-IDF 矩陣建立完成: "
        f"{tfidf_matrix.shape[0]} 篇文件 × {tfidf_matrix.shape[1]} 個詞彙"
    )

    return tfidf_matrix, feature_names


def get_top_keywords(
    tfidf_matrix: spmatrix,
    feature_names: NDArray[np.str_],
    top_n: int = 50,
) -> list[tuple[str, float]]:
    """從 TF-IDF 矩陣中提取前 N 個關鍵字。

    計算每個詞彙在整個語料庫中的平均 TF-IDF 分數，
    依分數由高到低排序後回傳前 N 個關鍵字及其分數。

    Parameters
    ----------
    tfidf_matrix : spmatrix
        TF-IDF 稀疏矩陣，形狀為 (文件數, 詞彙數)。
    feature_names : NDArray[np.str_]
        與矩陣欄位對應的詞彙名稱陣列。
    top_n : int, optional
        要提取的關鍵字數量。預設為 ``50``。

    Returns
    -------
    list[tuple[str, float]]
        排序後的 ``(名詞, 平均TF-IDF分數)`` 列表，長度最多為 ``top_n``。

    Examples
    --------
    >>> keywords = get_top_keywords(matrix, names, top_n=10)
    >>> keywords[0]
    ('사과', 0.3521)
    """
    # 計算每個詞彙在所有文件中的平均 TF-IDF 分數
    mean_scores: NDArray[np.float64] = np.asarray(
        tfidf_matrix.mean(axis=0)
    ).flatten()

    # 建立 (詞彙, 分數) 配對並排序
    word_scores = list(zip(feature_names, mean_scores))
    word_scores.sort(key=lambda x: x[1], reverse=True)

    # 取前 N 個（若詞彙數不足 N 則全部回傳）
    top_keywords = [
        (word, round(float(score), 6))
        for word, score in word_scores[:top_n]
    ]

    return top_keywords


def get_document_keywords(
    tfidf_matrix: spmatrix,
    feature_names: NDArray[np.str_],
    doc_index: int,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """取得單篇文件的前 N 個關鍵字。

    提取指定文件在 TF-IDF 矩陣中分數最高的詞彙，
    可用於分析個別文件的主題。

    Parameters
    ----------
    tfidf_matrix : spmatrix
        TF-IDF 稀疏矩陣。
    feature_names : NDArray[np.str_]
        詞彙名稱陣列。
    doc_index : int
        文件的索引值（0-based）。
    top_n : int, optional
        要提取的關鍵字數量。預設為 ``10``。

    Returns
    -------
    list[tuple[str, float]]
        該文件的前 N 個 ``(名詞, TF-IDF分數)`` 列表。

    Raises
    ------
    IndexError
        當 ``doc_index`` 超出矩陣範圍時。

    Examples
    --------
    >>> doc_kw = get_document_keywords(matrix, names, doc_index=0, top_n=5)
    >>> doc_kw[0]
    ('팬', 0.4215)
    """
    if doc_index < 0 or doc_index >= tfidf_matrix.shape[0]:
        raise IndexError(
            f"文件索引 {doc_index} 超出範圍 "
            f"(共 {tfidf_matrix.shape[0]} 篇文件，索引 0-{tfidf_matrix.shape[0] - 1})"
        )

    doc_scores: NDArray[np.float64] = np.asarray(
        tfidf_matrix[doc_index].todense()
    ).flatten()

    word_scores = list(zip(feature_names, doc_scores))
    word_scores.sort(key=lambda x: x[1], reverse=True)

    top_keywords = [
        (word, round(float(score), 6))
        for word, score in word_scores[:top_n]
        if score > 0
    ]

    return top_keywords
