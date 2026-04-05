"""
cooccurrence.py — 共現矩陣建構模組

從原始文本中計算 TF-IDF 關鍵字之間的共現次數，
建立對稱共現矩陣並轉換為 NetworkX 圖形結構。
"""

from collections.abc import Callable
from itertools import combinations

import networkx as nx
import pandas as pd


def build_cooccurrence_matrix(
    documents: list[str],
    keywords: list[str],
    tokenizer: Callable[[str], list[str]],
) -> pd.DataFrame:
    """建立關鍵字共現矩陣。

    逐篇文件提取名詞，只保留在 ``keywords`` 清單中的詞，
    對每篇文件中出現的關鍵字做兩兩配對，累加共現次數。

    Parameters
    ----------
    documents : list[str]
        清理後的文本列表，每個元素為一篇文件。
    keywords : list[str]
        TF-IDF 篩選後的關鍵字列表（例如前 50 名）。
    tokenizer : Callable[[str], list[str]]
        名詞提取函式，接受文本字串、回傳名詞列表。

    Returns
    -------
    pd.DataFrame
        以關鍵字為行列索引的對稱共現矩陣，
        對角線為 0（自身不算共現）。

    Examples
    --------
    >>> matrix = build_cooccurrence_matrix(docs, top_50_words, tokenizer)
    >>> matrix.shape
    (50, 50)
    """
    keyword_set = set(keywords)

    # 初始化空矩陣
    matrix = pd.DataFrame(
        0, index=keywords, columns=keywords, dtype=int
    )

    for doc in documents:
        # 提取名詞並只保留關鍵字
        nouns = tokenizer(doc)
        present_keywords = list(set(nouns) & keyword_set)

        # 對每篇文件中出現的關鍵字做兩兩配對
        for word_a, word_b in combinations(present_keywords, 2):
            matrix.at[word_a, word_b] += 1
            matrix.at[word_b, word_a] += 1

    total_pairs = int(matrix.values.sum() / 2)
    print(f"[cooccurrence] 共現矩陣建立完成: {len(keywords)}×{len(keywords)}, 共 {total_pairs} 個共現配對")

    return matrix


def matrix_to_graph(
    cooccurrence_df: pd.DataFrame,
    min_weight: int = 2,
) -> nx.Graph:
    """將共現矩陣轉換為 NetworkX 無向加權圖。

    矩陣中的非零值成為圖的邊，邊的權重為共現次數。
    可透過 ``min_weight`` 過濾太弱的連結。

    Parameters
    ----------
    cooccurrence_df : pd.DataFrame
        共現矩陣（對稱矩陣，由 :func:`build_cooccurrence_matrix` 產生）。
    min_weight : int, optional
        最小邊權重閾值，共現次數低於此值的邊將被忽略。預設為 ``2``。

    Returns
    -------
    nx.Graph
        無向加權圖，節點為關鍵字，邊權重為共現次數。

    Examples
    --------
    >>> G = matrix_to_graph(matrix, min_weight=2)
    >>> G.number_of_nodes()
    48
    >>> G.number_of_edges()
    215
    """
    graph = nx.Graph()

    keywords = list(cooccurrence_df.index)
    graph.add_nodes_from(keywords)

    for i, word_a in enumerate(keywords):
        for j, word_b in enumerate(keywords):
            if j <= i:
                continue
            weight = cooccurrence_df.at[word_a, word_b]
            if weight >= min_weight:
                graph.add_edge(word_a, word_b, weight=weight)

    # 移除沒有邊的孤立節點
    isolated = list(nx.isolates(graph))
    graph.remove_nodes_from(isolated)

    if isolated:
        print(f"[cooccurrence] 移除 {len(isolated)} 個孤立節點（共現次數不足）")

    print(
        f"[cooccurrence] 網絡圖建立完成: "
        f"{graph.number_of_nodes()} 個節點, {graph.number_of_edges()} 條邊"
    )

    return graph
