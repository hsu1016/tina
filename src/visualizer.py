"""
visualizer.py — 視覺化輸出模組

負責繪製所有圖表，包含語意網絡圖、中心性長條圖、
CONCOR 樹狀圖、分群網絡圖及各小群獨立網絡圖。
使用 Malgun Gothic 字體以正確顯示韓文。
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 非互動後端，避免 tkinter 警告
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage


# 分群配色方案（最多 8 組）
CLUSTER_COLORS = [
    "#4C72B0",  # 藍
    "#DD8452",  # 橘
    "#55A868",  # 綠
    "#C44E52",  # 紅
    "#8172B3",  # 紫
    "#937860",  # 棕
    "#DA8BC3",  # 粉
    "#8C8C8C",  # 灰
]


def setup_korean_font() -> None:
    """設定 matplotlib 使用韓文字體。

    在 Windows 環境下使用內建的 Malgun Gothic 字體，
    並修正負號顯示問題。應在所有繪圖操作前呼叫一次。
    """
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150


def plot_semantic_network(
    graph: nx.Graph,
    centralities: pd.DataFrame,
    output_path: str | Path,
    title: str = "50 Keywords Semantic Network",
) -> None:
    """繪製 50 個關鍵字的完整語意網絡圖。

    節點大小反映連結中心性，節點顏色反映中介中心性，
    邊的粗細反映共現次數。使用力導向佈局排列節點。

    Parameters
    ----------
    graph : nx.Graph
        共現網絡圖。
    centralities : pd.DataFrame
        中心性報表。
    output_path : str | Path
        圖片儲存路徑。
    title : str, optional
        圖表標題。
    """
    setup_korean_font()

    if graph.number_of_nodes() == 0:
        print("[visualizer] 網絡圖為空，跳過繪製")
        return

    fig, ax = plt.subplots(1, 1, figsize=(16, 12))

    # 佈局
    pos = nx.spring_layout(graph, k=2.0, iterations=50, seed=42)

    # 節點屬性
    cent_map = dict(zip(centralities["名詞"], centralities["連結中心性"]))
    betw_map = dict(zip(centralities["名詞"], centralities["中介中心性"]))

    nodes = list(graph.nodes())
    node_sizes = [max(cent_map.get(n, 0) * 3000, 200) for n in nodes]
    node_colors = [betw_map.get(n, 0) for n in nodes]

    # 邊屬性
    edges = list(graph.edges(data=True))
    edge_weights = [e[2].get("weight", 1) for e in edges]
    max_w = max(edge_weights) if edge_weights else 1
    edge_widths = [0.5 + (w / max_w) * 3.0 for w in edge_weights]
    edge_alphas = [0.2 + (w / max_w) * 0.6 for w in edge_weights]

    # 繪製邊
    for (u, v, d), width, alpha in zip(edges, edge_widths, edge_alphas):
        nx.draw_networkx_edges(
            graph, pos, edgelist=[(u, v)],
            width=width, alpha=alpha, edge_color="#888888", ax=ax,
        )

    # 繪製節點
    scatter = nx.draw_networkx_nodes(
        graph, pos, nodelist=nodes,
        node_size=node_sizes, node_color=node_colors,
        cmap=plt.cm.YlOrRd, alpha=0.85, ax=ax,
        edgecolors="#333333", linewidths=0.5,
    )

    # 繪製標籤
    nx.draw_networkx_labels(
        graph, pos, font_size=8,
        font_family="Malgun Gothic", ax=ax,
    )

    # 色階條
    if scatter is not None:
        cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.02)
        cbar.set_label("Betweenness Centrality", fontsize=10)

    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"[visualizer] 語意網絡圖已儲存: {output_path}")


def plot_centrality_chart(
    centralities: pd.DataFrame,
    output_path: str | Path,
    top_n: int = 20,
) -> None:
    """繪製三大中心性指標的水平長條圖。

    以三欄子圖分別顯示連結、中介、接近中心性的前 N 名。

    Parameters
    ----------
    centralities : pd.DataFrame
        中心性報表。
    output_path : str | Path
        圖片儲存路徑。
    top_n : int, optional
        每個指標顯示的前 N 名。預設為 ``20``。
    """
    setup_korean_font()

    fig, axes = plt.subplots(1, 3, figsize=(18, 8))

    metrics = [
        ("連結中心性", "Degree Centrality", "#4C72B0"),
        ("中介中心性", "Betweenness Centrality", "#DD8452"),
        ("接近中心性", "Closeness Centrality", "#55A868"),
    ]

    for ax, (col, eng_title, color) in zip(axes, metrics):
        top = centralities.nlargest(top_n, col)
        y_pos = range(len(top) - 1, -1, -1)

        ax.barh(
            list(y_pos), top[col].values,
            color=color, alpha=0.8, edgecolor="white",
        )
        ax.set_yticks(list(y_pos))
        ax.set_yticklabels(top["名詞"].values, fontsize=9)
        ax.set_title(eng_title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Score", fontsize=10)

    plt.suptitle(
        f"Centrality Top {top_n}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"[visualizer] 中心性長條圖已儲存: {output_path}")


def plot_dendrogram(
    cooccurrence_df: pd.DataFrame,
    output_path: str | Path,
    title: str = "CONCOR Dendrogram",
) -> None:
    """繪製 CONCOR 階層分群樹狀圖。

    使用 scipy 的階層分群方法繪製樹狀圖，
    橫軸為關鍵字名詞。

    Parameters
    ----------
    cooccurrence_df : pd.DataFrame
        共現矩陣。
    output_path : str | Path
        圖片儲存路徑。
    title : str, optional
        圖表標題。
    """
    setup_korean_font()

    matrix = cooccurrence_df.values.astype(float)
    labels = list(cooccurrence_df.index)

    # 將共現矩陣轉為距離矩陣（共現越多 → 距離越短）
    max_val = matrix.max() if matrix.max() > 0 else 1
    distance_matrix = max_val - matrix
    np.fill_diagonal(distance_matrix, 0)

    # 取上三角形成壓縮距離向量
    from scipy.spatial.distance import squareform
    condensed = squareform(distance_matrix, checks=False)

    # 階層分群
    linked = linkage(condensed, method="ward")

    fig, ax = plt.subplots(1, 1, figsize=(16, 8))

    dendrogram(
        linked,
        labels=labels,
        leaf_rotation=90,
        leaf_font_size=8,
        ax=ax,
        color_threshold=0,
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Distance", fontsize=11)
    ax.tick_params(axis="x", labelsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"[visualizer] 樹狀圖已儲存: {output_path}")


def plot_concor_network(
    graph: nx.Graph,
    clusters: dict[str, int],
    output_path: str | Path,
    title: str = "CONCOR Cluster Network",
) -> None:
    """繪製 CONCOR 分群著色網絡圖。

    同一群組的節點使用相同顏色，方便辨識群組結構。

    Parameters
    ----------
    graph : nx.Graph
        共現網絡圖。
    clusters : dict[str, int]
        CONCOR 分群結果。
    output_path : str | Path
        圖片儲存路徑。
    title : str, optional
        圖表標題。
    """
    setup_korean_font()

    if graph.number_of_nodes() == 0:
        print("[visualizer] 網絡圖為空，跳過繪製")
        return

    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    pos = nx.spring_layout(graph, k=2.0, iterations=50, seed=42)

    # 為每個節點分配顏色
    nodes = list(graph.nodes())
    node_colors = [
        CLUSTER_COLORS[(clusters.get(n, 1) - 1) % len(CLUSTER_COLORS)]
        for n in nodes
    ]

    # 邊
    edges = list(graph.edges(data=True))
    edge_weights = [e[2].get("weight", 1) for e in edges]
    max_w = max(edge_weights) if edge_weights else 1
    edge_widths = [0.3 + (w / max_w) * 2.5 for w in edge_weights]

    # 區分群內邊與群間邊
    edge_colors = []
    edge_styles = []
    for u, v, _ in edges:
        if clusters.get(u) == clusters.get(v):
            edge_colors.append("#666666")
            edge_styles.append("solid")
        else:
            edge_colors.append("#CCCCCC")
            edge_styles.append("dashed")

    # 繪製邊（分兩批：實線和虛線）
    solid_edges = [(u, v) for (u, v, _), s in zip(edges, edge_styles) if s == "solid"]
    dashed_edges = [(u, v) for (u, v, _), s in zip(edges, edge_styles) if s == "dashed"]
    solid_widths = [w for w, s in zip(edge_widths, edge_styles) if s == "solid"]
    dashed_widths = [w for w, s in zip(edge_widths, edge_styles) if s == "dashed"]

    if dashed_edges:
        nx.draw_networkx_edges(
            graph, pos, edgelist=dashed_edges,
            width=dashed_widths, alpha=0.2,
            edge_color="#CCCCCC", style="dashed", ax=ax,
        )
    if solid_edges:
        nx.draw_networkx_edges(
            graph, pos, edgelist=solid_edges,
            width=solid_widths, alpha=0.5,
            edge_color="#666666", ax=ax,
        )

    # 繪製節點
    degree_dict = dict(graph.degree())
    node_sizes = [max(degree_dict.get(n, 1) * 120, 200) for n in nodes]

    nx.draw_networkx_nodes(
        graph, pos, nodelist=nodes,
        node_size=node_sizes, node_color=node_colors,
        alpha=0.85, ax=ax,
        edgecolors="#333333", linewidths=0.5,
    )

    nx.draw_networkx_labels(
        graph, pos, font_size=8,
        font_family="Malgun Gothic", ax=ax,
    )

    # 圖例
    unique_clusters = sorted(set(clusters.values()))
    legend_handles = []
    for cid in unique_clusters:
        color = CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)]
        members = [k for k, v in clusters.items() if v == cid and k in graph.nodes()]
        handle = plt.Line2D(
            [0], [0], marker="o", color="w",
            markerfacecolor=color, markersize=10,
            label=f"Cluster {cid} ({len(members)})",
        )
        legend_handles.append(handle)

    ax.legend(handles=legend_handles, loc="upper left", fontsize=10)
    ax.set_title(title, fontsize=16, fontweight="bold", pad=20)
    ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"[visualizer] 分群網絡圖已儲存: {output_path}")


def plot_cluster_subgraphs(
    graph: nx.Graph,
    clusters: dict[str, int],
    centralities: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """為每個 CONCOR 群組繪製獨立的子網絡圖。

    每個群組生成一張只包含該群節點與群內邊的網絡圖，
    節點大小反映群內 degree，標題顯示群組編號與核心詞。

    Parameters
    ----------
    graph : nx.Graph
        共現網絡圖。
    clusters : dict[str, int]
        CONCOR 分群結果。
    centralities : pd.DataFrame
        中心性報表。
    output_dir : str | Path
        圖片輸出目錄。
    """
    setup_korean_font()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unique_clusters = sorted(set(clusters.values()))

    for cid in unique_clusters:
        # 取該群的節點
        cluster_nodes = [
            n for n in graph.nodes()
            if clusters.get(n) == cid
        ]

        if len(cluster_nodes) < 2:
            print(f"[visualizer] 群組 {cid} 節點不足 2 個，跳過")
            continue

        # 建立子圖（只包含群內的邊）
        subgraph = graph.subgraph(cluster_nodes).copy()

        # 找出該群核心詞
        cent_sub = centralities[centralities["名詞"].isin(cluster_nodes)]
        if not cent_sub.empty:
            core_word = cent_sub.loc[cent_sub["連結中心性"].idxmax(), "名詞"]
        else:
            core_word = cluster_nodes[0]

        color = CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)]

        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        pos = nx.spring_layout(subgraph, k=2.5, iterations=50, seed=42)

        # 邊
        edges = list(subgraph.edges(data=True))
        if edges:
            edge_weights = [e[2].get("weight", 1) for e in edges]
            max_w = max(edge_weights) if edge_weights else 1
            edge_widths = [0.5 + (w / max_w) * 3.0 for w in edge_weights]

            nx.draw_networkx_edges(
                subgraph, pos,
                width=edge_widths, alpha=0.4,
                edge_color="#888888", ax=ax,
            )

        # 節點
        degree_dict = dict(subgraph.degree())
        max_deg = max(degree_dict.values()) if degree_dict else 1
        node_sizes = [max((degree_dict.get(n, 1) / max_deg) * 2000, 300) for n in cluster_nodes]

        nx.draw_networkx_nodes(
            subgraph, pos,
            node_size=node_sizes, node_color=color,
            alpha=0.85, ax=ax,
            edgecolors="#333333", linewidths=0.8,
        )

        nx.draw_networkx_labels(
            subgraph, pos, font_size=10,
            font_family="Malgun Gothic", ax=ax,
        )

        # 邊的權重標籤 (若邊太多則不顯示，避免數字重疊變成一團黑)
        if edges and len(edges) <= 20:
            edge_labels = {(u, v): d.get("weight", "") for u, v, d in edges}
            nx.draw_networkx_edge_labels(
                subgraph, pos, edge_labels=edge_labels,
                font_size=7, ax=ax,
            )

        ax.set_title(
            f"Cluster {cid} (Core: {core_word}, {len(cluster_nodes)} words)",
            fontsize=14, fontweight="bold", pad=15,
        )
        ax.axis("off")

        output_path = output_dir / f"cluster_{cid}_network.png"
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close()

        print(f"[visualizer] 群組 {cid} 網絡圖已儲存: {output_path}")
