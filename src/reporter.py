"""
reporter.py — 結果輸出模組

負責將 TF-IDF 分析結果、中心性指標排名及 CONCOR 分群結果
以格式化表格印出至終端機，並提供儲存為 CSV 檔案的功能。
"""

import csv
from pathlib import Path

import pandas as pd


def print_top_keywords(keywords: list[tuple[str, float]]) -> None:
    """在終端機以格式化表格印出關鍵字排名。

    以對齊的表格格式顯示排名、名詞與 TF-IDF 分數，
    方便快速瀏覽分析結果。

    Parameters
    ----------
    keywords : list[tuple[str, float]]
        關鍵字列表，每個元素為 ``(名詞, TF-IDF分數)``。

    Examples
    --------
    >>> print_top_keywords([("사과", 0.35), ("반성", 0.28)])
    ╔══════╦════════════╦════════════╗
    ║ 排名 ║ 名詞       ║ TF-IDF 分數║
    ╠══════╬════════════╬════════════╣
    ║    1 ║ 사과       ║   0.350000 ║
    ║    2 ║ 반성       ║   0.280000 ║
    ╚══════╩════════════╩════════════╝
    """
    if not keywords:
        print("[reporter] 沒有關鍵字可顯示。")
        return

    # 表格格式設定
    col_rank = 6
    col_word = 14
    col_score = 12

    # 表頭
    print()
    print(f"╔{'═' * col_rank}╦{'═' * col_word}╦{'═' * col_score}╗")
    print(
        f"║{'排名':^{col_rank - 2}}║{'名詞':^{col_word - 4}}║"
        f"{'TF-IDF 分數':^{col_score - 4}}║"
    )
    print(f"╠{'═' * col_rank}╬{'═' * col_word}╬{'═' * col_score}╣")

    # 資料列
    for i, (word, score) in enumerate(keywords, start=1):
        print(f"║{i:>{col_rank - 1}} ║ {word:<{col_word - 3}}║ {score:>{col_score - 3}.6f} ║")

    # 表尾
    print(f"╚{'═' * col_rank}╩{'═' * col_word}╩{'═' * col_score}╝")
    print()


def save_to_csv(
    keywords: list[tuple[str, float]],
    output_path: str | Path,
) -> None:
    """將關鍵字分析結果儲存為 CSV 檔案。

    輸出的 CSV 包含三個欄位：排名、名詞、TF-IDF 分數。
    若輸出目錄不存在，會自動建立。

    Parameters
    ----------
    keywords : list[tuple[str, float]]
        關鍵字列表，每個元素為 ``(名詞, TF-IDF分數)``。
    output_path : str | Path
        輸出檔案路徑。

    Examples
    --------
    >>> save_to_csv(keywords, "output/tfidf_results.csv")
    [reporter] 結果已儲存至: output/tfidf_results.csv
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, mode="w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["排名", "名詞", "TF-IDF 分數"])

        for i, (word, score) in enumerate(keywords, start=1):
            writer.writerow([i, word, f"{score:.6f}"])

    print(f"[reporter] 結果已儲存至: {output_path}")


def print_summary(
    total_docs: int,
    total_vocab: int,
    top_n: int,
) -> None:
    """印出分析摘要資訊。

    顯示語料庫的基本統計資訊與分析參數。

    Parameters
    ----------
    total_docs : int
        語料庫中的文件總數。
    total_vocab : int
        TF-IDF 矩陣中的不重複詞彙總數。
    top_n : int
        提取的關鍵字數量。

    Examples
    --------
    >>> print_summary(24, 350, 50)
    ┌─────────────────────────────────┐
    │        分析摘要                  │
    ├─────────────────────────────────┤
    │ 文件總數:        24              │
    │ 不重複名詞數:    350             │
    │ 提取關鍵字數:    50              │
    └─────────────────────────────────┘
    """
    print()
    print("┌─────────────────────────────────┐")
    print("│          分析摘要                │")
    print("├─────────────────────────────────┤")
    print(f"│  文件總數:       {total_docs:<15}│")
    print(f"│  不重複名詞數:   {total_vocab:<15}│")
    print(f"│  提取關鍵字數:   {top_n:<15}│")
    print("└─────────────────────────────────┘")
    print()


def print_centrality_report(
    centralities: pd.DataFrame,
    top_n: int = 15,
) -> None:
    """在終端機印出中心性指標排名表。

    以表格格式顯示前 N 名在三大中心性指標的數值與排名。

    Parameters
    ----------
    centralities : pd.DataFrame
        中心性報表（由 :func:`centrality.compute_centralities` 產生）。
    top_n : int, optional
        顯示的前 N 名。預設為 ``15``。
    """
    print()
    print(f"  中心性指標 Top {top_n}")
    print("─" * 70)
    header = f"{'排名':<5}{'名詞':<10}{'連結中心性':<12}{'中介中心性':<12}{'接近中心性':<12}"
    print(header)
    print("─" * 70)

    for i, row in centralities.head(top_n).iterrows():
        print(
            f"{i + 1:<5}"
            f"{row['名詞']:<10}"
            f"{row['連結中心性']:<12.6f}"
            f"{row['中介中心性']:<12.6f}"
            f"{row['接近中心性']:<12.6f}"
        )

    print("─" * 70)
    print()


def save_centrality_csv(
    centralities: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """將中心性指標結果儲存為 CSV 檔案。

    Parameters
    ----------
    centralities : pd.DataFrame
        中心性報表。
    output_path : str | Path
        輸出檔案路徑。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    centralities.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[reporter] 中心性報表已儲存至: {output_path}")


def print_cluster_report(
    cluster_summary: pd.DataFrame,
) -> None:
    """在終端機印出 CONCOR 分群結果摘要。

    依群組顯示各群成員與核心詞，方便快速理解分群結構。

    Parameters
    ----------
    cluster_summary : pd.DataFrame
        合併了分群與中心性的報表
        （由 :func:`concor.get_cluster_summary` 產生）。
    """
    print()
    print("  CONCOR 分群結果")
    print("═" * 60)

    for cid in sorted(cluster_summary["群組"].unique()):
        group = cluster_summary[cluster_summary["群組"] == cid]
        core = group[group["核心詞"] == True]
        core_word = core["名詞"].values[0] if not core.empty else "N/A"

        print(f"\n  [群組 {cid}] 核心詞: {core_word} | 成員數: {len(group)}")
        print(f"  成員: {', '.join(group['名詞'].tolist())}")

    print()
    print("═" * 60)
    print()


def save_cluster_csv(
    cluster_summary: pd.DataFrame,
    output_path: str | Path,
) -> None:
    """將 CONCOR 分群結果儲存為 CSV 檔案。

    Parameters
    ----------
    cluster_summary : pd.DataFrame
        分群報表。
    output_path : str | Path
        輸出檔案路徑。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cluster_summary.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[reporter] 分群報表已儲存至: {output_path}")
