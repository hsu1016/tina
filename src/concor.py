"""
concor.py — CONCOR 分群分析模組

實作 CONvergence of iterated CORrelations (CONCOR) 演算法，
透過反覆計算 Pearson 相關係數矩陣使其收斂，
再依正負值將節點遞迴二分為結構等價群組。
"""

import numpy as np
import pandas as pd


def _correlate_columns(matrix: np.ndarray) -> np.ndarray:
    """計算矩陣各欄位之間的 Pearson 相關係數。

    處理常數欄位（標準差為 0）的情況，
    將其相關係數設為 0 以避免 NaN。

    Parameters
    ----------
    matrix : np.ndarray
        輸入矩陣。

    Returns
    -------
    np.ndarray
        相關係數矩陣。
    """
    n = matrix.shape[1]

    # 若矩陣只有 1 欄或更少，回傳全 1 矩陣
    if n <= 1:
        return np.ones((n, n))

    # 計算相關係數
    corr = np.corrcoef(matrix, rowvar=False)

    # 處理 NaN（當某欄位標準差為 0 時會產生 NaN）
    corr = np.nan_to_num(corr, nan=0.0)

    return corr


def _iterate_correlation(
    matrix: np.ndarray,
    max_iterations: int = 25,
) -> np.ndarray:
    """反覆計算相關係數矩陣直到收斂。

    CONCOR 的核心步驟：不斷對矩陣求 Pearson 相關係數，
    最終矩陣中的值會收斂至 +1 或 -1。

    Parameters
    ----------
    matrix : np.ndarray
        初始矩陣（通常為共現矩陣或其子矩陣）。
    max_iterations : int, optional
        最大迭代次數。預設為 ``25``。

    Returns
    -------
    np.ndarray
        收斂後的相關矩陣。
    """
    current = matrix.astype(float).copy()

    for _ in range(max_iterations):
        current = _correlate_columns(current)

    return current


def _split_by_correlation(
    labels: list[str],
    matrix: np.ndarray,
    max_iterations: int = 25,
) -> tuple[list[str], list[str]]:
    """根據收斂後的相關矩陣將標籤二分為兩組。

    取收斂矩陣第一列的值，正值歸為一組、負值歸為另一組。

    Parameters
    ----------
    labels : list[str]
        當前要分割的節點標籤列表。
    matrix : np.ndarray
        對應的子矩陣。
    max_iterations : int, optional
        CONCOR 迭代次數。預設為 ``25``。

    Returns
    -------
    tuple[list[str], list[str]]
        分割後的兩組標籤列表。
    """
    if len(labels) <= 1:
        return labels, []

    converged = _iterate_correlation(matrix, max_iterations)

    # 取第一列作為分割依據
    first_row = converged[0]

    group_a = [labels[i] for i in range(len(labels)) if first_row[i] >= 0]
    group_b = [labels[i] for i in range(len(labels)) if first_row[i] < 0]

    # 若某一組為空（所有值都相同），強制平分
    if not group_a or not group_b:
        mid = len(labels) // 2
        group_a = labels[:mid]
        group_b = labels[mid:]

    return group_a, group_b


def run_concor(
    cooccurrence_df: pd.DataFrame,
    max_iterations: int = 25,
    num_splits: int = 2,
) -> dict[str, int]:
    """執行 CONCOR 分群分析。

    透過遞迴二分法將關鍵字分為 2^num_splits 個群組。
    每次分割都是對當前群組的子矩陣進行 CONCOR 迭代相關，
    再依收斂後的正負值分為兩半。

    Parameters
    ----------
    cooccurrence_df : pd.DataFrame
        共現矩陣（對稱，由 :func:`cooccurrence.build_cooccurrence_matrix` 產生）。
    max_iterations : int, optional
        每輪 CONCOR 的迭代次數。預設為 ``25``。
    num_splits : int, optional
        遞迴分割的層數。最終群組數為 ``2 ** num_splits``。
        預設為 ``2``（產出 4 個群組）。

    Returns
    -------
    dict[str, int]
        ``{關鍵字: 群組編號}`` 的映射，群組編號從 1 開始。

    Examples
    --------
    >>> clusters = run_concor(matrix, num_splits=2)
    >>> clusters
    {'사과': 1, '반성': 1, '여러분': 2, ...}
    """
    labels = list(cooccurrence_df.index)
    matrix = cooccurrence_df.values

    # 遞迴二分：每層把每個群組再分成兩半
    groups = [(labels, matrix)]

    for split_round in range(num_splits):
        next_groups = []
        for grp_labels, grp_matrix in groups:
            if len(grp_labels) <= 1:
                next_groups.append((grp_labels, grp_matrix))
                continue

            group_a, group_b = _split_by_correlation(
                grp_labels, grp_matrix, max_iterations
            )

            # 取出子矩陣
            for sub_labels in [group_a, group_b]:
                if sub_labels:
                    indices = [labels.index(l) for l in sub_labels]
                    sub_matrix = matrix[np.ix_(indices, indices)]
                    next_groups.append((sub_labels, sub_matrix))

        groups = next_groups

    # 指定群組編號
    result: dict[str, int] = {}
    for cluster_id, (grp_labels, _) in enumerate(groups, start=1):
        for label in grp_labels:
            result[label] = cluster_id

    total_groups = len(set(result.values()))
    print(f"[concor] CONCOR 分群完成: {len(result)} 個詞分為 {total_groups} 個群組")

    for cid in sorted(set(result.values())):
        members = [k for k, v in result.items() if v == cid]
        print(f"  群組 {cid}: {len(members)} 個詞")

    return result


def get_cluster_summary(
    clusters: dict[str, int],
    centralities: pd.DataFrame,
) -> pd.DataFrame:
    """將 CONCOR 分群結果與中心性資料合併。

    產出包含群組編號與中心性指標的完整報表，
    並標示各群組中連結中心性最高的核心詞。

    Parameters
    ----------
    clusters : dict[str, int]
        CONCOR 分群結果，``{關鍵字: 群組編號}``。
    centralities : pd.DataFrame
        中心性報表（由 :func:`centrality.compute_centralities` 產生）。

    Returns
    -------
    pd.DataFrame
        合併後的 DataFrame，依群組編號排序，
        包含 ``群組``、``名詞``、三大中心性指標、``核心詞`` 欄位。

    Examples
    --------
    >>> summary = get_cluster_summary(clusters, centralities)
    >>> summary[summary["核心詞"] == True]
    """
    df = centralities.copy()
    df["群組"] = df["名詞"].map(clusters)

    # 標記各群組的核心詞（該群內連結中心性最高的詞）
    df["核心詞"] = False
    for cid in sorted(df["群組"].unique()):
        mask = df["群組"] == cid
        if mask.any():
            idx_max = df.loc[mask, "連結中心性"].idxmax()
            df.at[idx_max, "核心詞"] = True

    df = df.sort_values(["群組", "連結中心性"], ascending=[True, False])
    df = df.reset_index(drop=True)

    return df
