"""
main.py — 韓文語義網絡分析程式

串接四個分析階段，從 CSV 新聞資料中提取韓文名詞，
進行 TF-IDF 分析、建立共現矩陣、計算中心性指標、
執行 CONCOR 分群分析，並產出完整的報告與圖表。

支援依「危機類型」分組，為每個類型獨立執行完整分析。
所有結果以時間戳資料夾保存，確保歷次執行結果不覆蓋。

使用方式
--------
基本執行（全體 + 各危機類型）::

    uv run python main.py

只跑全體（不分組）::

    uv run python main.py --no-group

查看說明::

    uv run python main.py --help
"""

import argparse
import io
import sys
import time
from datetime import datetime
from pathlib import Path

# 修正 Windows 終端機的編碼問題（cp950 無法顯示韓文）
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace"
    )
    sys.stderr = io.TextIOWrapper(
        sys.stderr.buffer, encoding="utf-8", errors="replace"
    )

import config
from src.centrality import compute_centralities
from src.concor import get_cluster_summary, run_concor
from src.cooccurrence import build_cooccurrence_matrix, matrix_to_graph
from src.loader import load_csv, load_csv_grouped
from src.noun_extractor import create_tagger, make_noun_tokenizer
from src.preprocessor import preprocess_corpus
from src.reporter import (
    print_centrality_report,
    print_cluster_report,
    print_summary,
    print_top_keywords,
    save_centrality_csv,
    save_cluster_csv,
    save_to_csv,
)
from src.tfidf_analyzer import build_tfidf_matrix, get_top_keywords
from src.visualizer import (
    plot_centrality_chart,
    plot_cluster_subgraphs,
    plot_concor_network,
    plot_dendrogram,
    plot_semantic_network,
)


def parse_args() -> argparse.Namespace:
    """解析命令列參數。

    Returns
    -------
    argparse.Namespace
        解析後的參數物件。
    """
    parser = argparse.ArgumentParser(
        description="韓文語義網絡分析工具（TF-IDF + 共現 + 中心性 + CONCOR）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "範例:\n"
            "  uv run python main.py                    # 全體 + 各危機類型\n"
            "  uv run python main.py --no-group          # 只跑全體\n"
            "  uv run python main.py --top-n 30          # 前 30 個關鍵字\n"
            "  uv run python main.py --skip-plots        # 跳過圖表\n"
        ),
    )

    parser.add_argument(
        "--csv", type=str, default=str(config.DEFAULT_CSV_PATH),
        help=f"CSV 檔案路徑 (預設: {config.DEFAULT_CSV_PATH.name})",
    )
    parser.add_argument(
        "--column", type=str, default=config.CONTENT_COLUMN,
        help=f"內容欄位名稱 (預設: {config.CONTENT_COLUMN})",
    )
    parser.add_argument(
        "--group-column", type=str, default=config.GROUP_COLUMN,
        help=f"分組欄位名稱 (預設: {config.GROUP_COLUMN})",
    )
    parser.add_argument(
        "--encoding", type=str, default=config.ENCODING,
        help=f"CSV 編碼 (預設: {config.ENCODING})",
    )
    parser.add_argument(
        "--tagger", type=str, default=config.DEFAULT_TAGGER,
        choices=["okt", "komoran", "hannanum", "kkma"],
        help=f"KoNLPy 分詞器 (預設: {config.DEFAULT_TAGGER})",
    )
    parser.add_argument(
        "--top-n", type=int, default=config.TOP_N,
        help=f"關鍵字數量 (預設: {config.TOP_N})",
    )
    parser.add_argument(
        "--min-cooccurrence", type=int, default=config.MIN_COOCCURRENCE,
        help=f"共現最小邊權重 (預設: {config.MIN_COOCCURRENCE})",
    )
    parser.add_argument(
        "--concor-splits", type=int, default=config.CONCOR_NUM_SPLITS,
        help=f"CONCOR 分割層數 (預設: {config.CONCOR_NUM_SPLITS})",
    )
    parser.add_argument(
        "--no-group", action="store_true",
        help="不依危機類型分組，只執行全體分析",
    )
    parser.add_argument(
        "--skip-plots", action="store_true",
        help="跳過圖表生成（純 CSV 模式）",
    )

    return parser.parse_args()


def run_analysis(
    documents: list[str],
    output_dir: Path,
    label: str,
    tokenizer,
    args: argparse.Namespace,
) -> None:
    """執行完整的四階段語義網絡分析。

    此函式為可重複呼叫的核心分析流程，可對不同的文件子集執行，
    每次將結果寫入指定的 ``output_dir``。

    Parameters
    ----------
    documents : list[str]
        原始文本列表（尚未前處理）。
    output_dir : Path
        此次分析結果的輸出目錄。
    label : str
        此次分析的標籤名稱（例如 ``"全體"``、``"위반"``），
        用於顯示在終端機輸出中。
    tokenizer : Callable
        名詞提取 tokenizer 函式。
    args : argparse.Namespace
        命令列參數。
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # Step 1: TF-IDF 分析
    # ================================================================
    print(f"\n{'─' * 60}")
    print(f"  Step 1/4: TF-IDF Analysis")
    print(f"{'─' * 60}")

    cleaned_docs = preprocess_corpus(documents)

    if len(cleaned_docs) < 2:
        print(f"[WARNING] '{label}' 的文件數不足 2 篇，跳過分析。")
        return

    tfidf_matrix, feature_names = build_tfidf_matrix(
        documents=cleaned_docs, tokenizer=tokenizer,
    )

    # 動態調整 top_n（不能大於實際詞彙數）
    actual_top_n = min(args.top_n, len(feature_names))

    top_keywords = get_top_keywords(
        tfidf_matrix=tfidf_matrix,
        feature_names=feature_names,
        top_n=actual_top_n,
    )

    print_summary(
        total_docs=tfidf_matrix.shape[0],
        total_vocab=tfidf_matrix.shape[1],
        top_n=actual_top_n,
    )
    print_top_keywords(top_keywords)
    save_to_csv(top_keywords, output_dir / "tfidf_results.csv")

    keyword_list = [word for word, _ in top_keywords]

    # ================================================================
    # Step 2: 共現矩陣
    # ================================================================
    print(f"\n{'─' * 60}")
    print(f"  Step 2/4: Co-occurrence Matrix")
    print(f"{'─' * 60}")

    cooccurrence_df = build_cooccurrence_matrix(
        documents=cleaned_docs, keywords=keyword_list, tokenizer=tokenizer,
    )

    cooccurrence_df.to_csv(
        output_dir / "cooccurrence_matrix.csv", encoding="utf-8-sig",
    )
    print(f"[reporter] 共現矩陣已儲存至: {output_dir / 'cooccurrence_matrix.csv'}")

    # 動態調整 min_cooccurrence（小資料集用 1）
    min_co = 1 if len(cleaned_docs) <= 5 else args.min_cooccurrence

    graph = matrix_to_graph(cooccurrence_df, min_weight=min_co)

    if graph.number_of_nodes() < 3:
        print(f"[WARNING] '{label}' 網絡節點不足 3 個，跳過後續分析。")
        return

    # ================================================================
    # Step 3: 中心性指標
    # ================================================================
    print(f"\n{'─' * 60}")
    print(f"  Step 3/4: Centrality Analysis")
    print(f"{'─' * 60}")

    centralities = compute_centralities(graph)
    print_centrality_report(centralities, top_n=min(15, len(centralities)))
    save_centrality_csv(centralities, output_dir / "centrality_report.csv")

    if not args.skip_plots:
        plot_semantic_network(
            graph, centralities, output_dir / "semantic_network.png",
            title=f"Semantic Network - {label}",
        )
        plot_centrality_chart(
            centralities, output_dir / "centrality_chart.png",
            top_n=min(20, len(centralities)),
        )

    # ================================================================
    # Step 4: CONCOR 分群
    # ================================================================
    print(f"\n{'─' * 60}")
    print(f"  Step 4/4: CONCOR Clustering")
    print(f"{'─' * 60}")

    # 動態調整分割層數（節點太少時減少層數）
    num_nodes = graph.number_of_nodes()
    actual_splits = args.concor_splits
    while 2 ** actual_splits > num_nodes // 2 and actual_splits > 1:
        actual_splits -= 1

    clusters = run_concor(
        cooccurrence_df,
        max_iterations=config.CONCOR_ITERATIONS,
        num_splits=actual_splits,
    )

    cluster_summary = get_cluster_summary(clusters, centralities)
    print_cluster_report(cluster_summary)
    save_cluster_csv(cluster_summary, output_dir / "concor_clusters.csv")

    if not args.skip_plots:
        plot_dendrogram(
            cooccurrence_df, output_dir / "dendrogram.png",
            title=f"CONCOR Dendrogram - {label}",
        )
        plot_concor_network(
            graph, clusters, output_dir / "concor_network.png",
            title=f"CONCOR Network - {label}",
        )
        plot_cluster_subgraphs(graph, clusters, centralities, output_dir)


def main() -> None:
    """主程式進入點。

    建立時間戳資料夾，依序執行：
    1. 全體分析（所有文件）
    2. 依「危機類型」分組，各類型獨立分析

    資料夾結構::

        output/
        └── YYYYMMDD_HHMMSS/
            ├── 全體/
            ├── 위반/
            ├── 실수/
            └── 팬덤 관계/
    """
    args = parse_args()

    # 建立時間戳根目錄
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.csv).parent.parent / "output" / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Korean Semantic Network Analysis")
    print("  TF-IDF + Co-occurrence + Centrality + CONCOR")
    print("=" * 60)
    print(f"  Output: {run_dir}")
    print(f"  Timestamp: {timestamp}")

    total_start = time.time()

    try:
        # 初始化分詞器（全程共用同一個實例）
        print("\n[init] 初始化分詞器...")
        tagger = create_tagger(args.tagger)
        tokenizer = make_noun_tokenizer(
            tagger=tagger,
            min_length=config.MIN_NOUN_LENGTH,
            stopwords=config.STOPWORDS,
        )

        # ==============================================================
        # 全體分析
        # ==============================================================
        print("\n" + "=" * 60)
        print("  [1] Overall Analysis (全體)")
        print("=" * 60)

        all_docs = load_csv(
            filepath=args.csv,
            content_column=args.column,
            encoding=args.encoding,
        )

        overall_dir = run_dir / "全體"
        run_analysis(all_docs, overall_dir, "全體", tokenizer, args)

        # ==============================================================
        # 依危機類型分組分析
        # ==============================================================
        if not args.no_group:
            grouped = load_csv_grouped(
                filepath=args.csv,
                content_column=args.column,
                group_column=args.group_column,
                encoding=args.encoding,
            )

            for i, (group_name, group_docs) in enumerate(grouped.items(), start=2):
                print("\n" + "=" * 60)
                print(f"  [{i}] Group Analysis: {group_name} ({len(group_docs)} docs)")
                print("=" * 60)

                group_dir = run_dir / group_name
                run_analysis(group_docs, group_dir, group_name, tokenizer, args)

        # ==============================================================
        # 完成摘要
        # ==============================================================
        total_elapsed = time.time() - total_start

        print("\n" + "=" * 60)
        print("  All Analysis Complete!")
        print("=" * 60)
        print(f"  Total time: {total_elapsed:.2f}s")
        print(f"  Output root: {run_dir}")
        print()

        # 列出所有子目錄及其檔案數
        for sub_dir in sorted(run_dir.iterdir()):
            if sub_dir.is_dir():
                files = [f for f in sub_dir.iterdir() if f.is_file()]
                total_size = sum(f.stat().st_size for f in files) / 1024
                print(f"  [{sub_dir.name}] {len(files)} files ({total_size:.1f} KB)")
                for f in sorted(files):
                    size_kb = f.stat().st_size / 1024
                    print(f"    - {f.name} ({size_kb:.1f} KB)")

        print("=" * 60)

    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Unexpected: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
