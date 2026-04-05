"""
noun_extractor.py — 名詞提取模組

封裝 KoNLPy 的形態素分析功能，提供名詞提取與
可注入 scikit-learn TfidfVectorizer 的 tokenizer 工廠函式。
"""

from collections.abc import Callable

from konlpy.tag import Hannanum, Kkma, Komoran, Okt


def create_tagger(tagger_name: str = "okt"):
    """根據名稱建立 KoNLPy 分詞器實例。

    工廠函式，支援 KoNLPy 內建的四種主要分詞器。

    Parameters
    ----------
    tagger_name : str, optional
        分詞器名稱，不區分大小寫。
        可選值: ``"okt"``, ``"komoran"``, ``"hannanum"``, ``"kkma"``。
        預設為 ``"okt"``。

    Returns
    -------
    Okt | Komoran | Hannanum | Kkma
        對應的 KoNLPy 分詞器實例。

    Raises
    ------
    ValueError
        當提供的分詞器名稱不在支援列表中時。

    Examples
    --------
    >>> tagger = create_tagger("okt")
    >>> type(tagger).__name__
    'Okt'
    """
    taggers = {
        "okt": Okt,
        "komoran": Komoran,
        "hannanum": Hannanum,
        "kkma": Kkma,
    }

    name_lower = tagger_name.lower()

    if name_lower not in taggers:
        available = ", ".join(taggers.keys())
        raise ValueError(
            f"不支援的分詞器: '{tagger_name}'。\n"
            f"可用的分詞器: {available}"
        )

    print(f"[noun_extractor] 初始化分詞器: {tagger_name.upper()}")
    return taggers[name_lower]()


def extract_nouns(
    text: str,
    tagger,
    min_length: int = 2,
    stopwords: set[str] | None = None,
) -> list[str]:
    """從單篇文本中提取名詞。

    使用指定的 KoNLPy 分詞器對文本進行名詞提取，
    並依據最小長度與停用詞表進行過濾。

    Parameters
    ----------
    text : str
        輸入的韓文文本。
    tagger
        KoNLPy 分詞器實例（需具備 ``.nouns()`` 方法）。
    min_length : int, optional
        名詞最小字元長度，短於此長度的名詞將被過濾。預設為 ``2``。
    stopwords : set[str] | None, optional
        停用詞集合。在此集合中的名詞將被排除。預設為 ``None``。

    Returns
    -------
    list[str]
        過濾後的名詞列表。

    Examples
    --------
    >>> from konlpy.tag import Okt
    >>> tagger = Okt()
    >>> extract_nouns("진심으로 죄송합니다", tagger)
    ['진심']
    """
    if not text or not text.strip():
        return []

    stopwords = stopwords or set()

    nouns = tagger.nouns(text)

    filtered = [
        noun for noun in nouns
        if len(noun) >= min_length and noun not in stopwords
    ]

    return filtered


def make_noun_tokenizer(
    tagger,
    min_length: int = 2,
    stopwords: set[str] | None = None,
) -> Callable[[str], list[str]]:
    """建立可直接注入 TfidfVectorizer 的 tokenizer 函式。

    回傳一個閉包函式，可作為 ``TfidfVectorizer(tokenizer=...)``
    的參數使用，將韓文文本轉換為名詞列表。

    Parameters
    ----------
    tagger
        KoNLPy 分詞器實例。
    min_length : int, optional
        名詞最小字元長度。預設為 ``2``。
    stopwords : set[str] | None, optional
        停用詞集合。預設為 ``None``。

    Returns
    -------
    Callable[[str], list[str]]
        接受文本字串、回傳名詞列表的函式。

    Examples
    --------
    >>> from konlpy.tag import Okt
    >>> tokenizer = make_noun_tokenizer(Okt())
    >>> tokenizer("대한민국은 아름다운 나라입니다")
    ['대한민국', '나라']
    """
    stopwords = stopwords or set()

    def tokenizer(text: str) -> list[str]:
        return extract_nouns(text, tagger, min_length, stopwords)

    return tokenizer
