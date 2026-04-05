"""
centrality.py — 中心性指標計算模組

從 NetworkX 圖形中計算三大中心性指標：
連結中心性、中介中心性、接近中心性，
並整合為排名報表。
"""

import networkx as nx
import pandas as pd


def compute_centralities(graph: nx.Graph) -> pd.DataFrame:
    """計算圖中所有節點的三大中心性指標。

    使用 NetworkX 內建函式計算以下指標：

    - **連結中心性 (Degree Centrality)**：
      該節點與多少其他節點有邊相連（正規化後）。
      數值越高表示該詞與越多關鍵字共現。

    - **中介中心性 (Betweenness Centrality)**：
      該節點位於多少對其他節點之間的最短路徑上。
      數值越高表示該詞是串聯不同話題群的關鍵橋樑。

    - **接近中心性 (Closeness Centrality)**：
      該節點到所有其他節點的最短路徑平均長度的倒數。
      數值越高表示該詞最靠近整體論述核心。

    Parameters
    ----------
    graph : nx.Graph
        無向加權圖（由 :func:`cooccurrence.matrix_to_graph` 產生）。

    Returns
    -------
    pd.DataFrame
        包含以下欄位的 DataFrame：

        - ``名詞``：關鍵字
        - ``連結中心性``：degree centrality
        - ``中介中心性``：betweenness centrality
        - ``接近中心性``：closeness centrality
        - ``連結排名``：依連結中心性的排名
        - ``中介排名``：依中介中心性的排名
        - ``接近排名``：依接近中心性的排名

        DataFrame 預設依連結中心性降序排列。

    Examples
    --------
    >>> centralities = compute_centralities(G)
    >>> centralities.head()
       名詞  連結中心性  中介中心性  接近中心性  連結排名  中介排名  接近排名
    0  사과    0.612     0.185     0.702       1       3       2
    """
    # 建立距離屬性供中介與接近中心性使用 (共現次數愈高，距離愈短)
    for u, v, d in graph.edges(data=True):
        # 避免除以零，共現次數最小為 1
        d["distance"] = 1.0 / max(d.get("weight", 1), 1)

    # 1. 加權連結中心性 (Weighted Degree Centrality)
    # 取代原本只看連線數的 degree_centrality
    weighted_degrees = dict(graph.degree(weight="weight"))
    max_deg = max(weighted_degrees.values()) if weighted_degrees else 1
    degree_cent = {n: v / max_deg for n, v in weighted_degrees.items()}

    # 2. 中介中心性 (使用 distance 作為權重)
    betweenness = nx.betweenness_centrality(graph, weight="distance")
    
    # 3. 接近中心性 (使用 distance 計算)
    raw_closeness = nx.closeness_centrality(graph, distance="distance")
    max_close = max(raw_closeness.values()) if raw_closeness else 1
    closeness = {k: v / max_close for k, v in raw_closeness.items()}

    df = pd.DataFrame({
        "名詞": list(degree_cent.keys()),
        "連結中心性": [round(v, 6) for v in degree_cent.values()],
        "中介中心性": [round(v, 6) for v in betweenness.values()],
        "接近中心性": [round(v, 6) for v in closeness.values()],
    })

    # 排名（降序，值越大排名越前）
    df["連結排名"] = df["連結中心性"].rank(ascending=False, method="min").astype(int)
    df["中介排名"] = df["中介中心性"].rank(ascending=False, method="min").astype(int)
    df["接近排名"] = df["接近中心性"].rank(ascending=False, method="min").astype(int)

    # 依連結中心性降序排列
    df = df.sort_values("連結中心性", ascending=False).reset_index(drop=True)

    print(f"[centrality] 中心性指標計算完成: {len(df)} 個節點")

    return df
