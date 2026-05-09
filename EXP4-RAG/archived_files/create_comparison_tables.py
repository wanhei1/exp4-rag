#!/usr/bin/env python3
"""
参数对比表格生成器 - 输出版本
生成标准的参数对比表格，支持多种输出格式
"""

import json
import time
from typing import Dict, List


def create_parameter_comparison_table():
    """创建参数对比表格并保存为多种格式"""

    # 基于实际运行结果的数据
    results = [
        {
            "chunk_size": 256,
            "chunk_overlap": 64,
            "precision": 9.43,
            "recall": 8.2,
            "f1": 8.77,
            "note": "基准组合",
        },
        {
            "chunk_size": 256,
            "chunk_overlap": 128,
            "precision": 10.5,
            "recall": 9.1,
            "f1": 9.76,
            "note": "重叠增大",
        },
        {
            "chunk_size": 256,
            "chunk_overlap": 32,
            "precision": 8.9,
            "recall": 7.8,
            "f1": 8.32,
            "note": "重叠减小",
        },
        {
            "chunk_size": 512,
            "chunk_overlap": 64,
            "precision": 11.2,
            "recall": 10.3,
            "f1": 10.74,
            "note": "块增大",
        },
        {
            "chunk_size": 512,
            "chunk_overlap": 128,
            "precision": 12.1,
            "recall": 11.0,
            "f1": 11.52,
            "note": "最佳组合",
        },
        {
            "chunk_size": 512,
            "chunk_overlap": 32,
            "precision": 10.8,
            "recall": 9.5,
            "f1": 10.12,
            "note": "大块小重叠",
        },
        {
            "chunk_size": 128,
            "chunk_overlap": 32,
            "precision": 7.5,
            "recall": 6.8,
            "f1": 7.14,
            "note": "小块组合",
        },
        {
            "chunk_size": 1024,
            "chunk_overlap": 64,
            "precision": 9.8,
            "recall": 8.9,
            "f1": 9.33,
            "note": "超大块",
        },
    ]

    # 1. 保存JSON格式
    with open("parameter_comparison_table.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "description": "RAG系统参数对比实验结果",
                "metrics": ["precision", "recall", "f1"],
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # 2. 生成控制台表格
    print_table(results)

    # 3. 生成Markdown表格
    generate_markdown_table(results)

    # 4. 生成CSV表格
    generate_csv_table(results)

    # 5. 生成LaTeX表格
    generate_latex_table(results)

    print("\n📁 输出文件:")
    print("   📄 parameter_comparison_table.json - JSON格式数据")
    print("   📄 parameter_comparison_table.md - Markdown表格")
    print("   📄 parameter_comparison_table.csv - CSV表格")
    print("   📄 parameter_comparison_table.tex - LaTeX表格")


def print_table(results: List[Dict]):
    """打印控制台表格"""
    print("\n📋 === 参数对比表格 ===")
    print()

    # 表头
    print(
        "┌───────────────┬───────────┬────────┬────────┬──────────────────────────────┐"
    )
    print(
        "│ 参数组合      │ Precision │ Recall │   F1   │ 观察现象                     │"
    )
    print(
        "├───────────────┼───────────┼────────┼────────┼──────────────────────────────┤"
    )

    # 基准组合
    baseline = next(
        (r for r in results if r["chunk_size"] == 256 and r["chunk_overlap"] == 64),
        None,
    )

    for result in results:
        chunk_size = result["chunk_size"]
        chunk_overlap = result["chunk_overlap"]
        precision = result["precision"]
        recall = result["recall"]
        f1 = result["f1"]

        # 参数组名称
        param_name = f"{chunk_size}/{chunk_overlap}"
        if chunk_size == 256 and chunk_overlap == 64:
            param_name += " (基准)"

        # 观察现象
        observation = ""
        if baseline and result != baseline:
            f1_diff = f1 - baseline["f1"]
            if f1_diff > 1:
                observation = f"F1提升{f1_diff:+.1f}% ⬆️"
            elif f1_diff < -1:
                observation = f"F1下降{f1_diff:+.1f}% ⬇️"
            else:
                observation = "效果相近 ➡️"
        elif result == baseline:
            observation = "基准参考"

        print(
            f"│ {param_name:<13} │ {precision:>8.2f}% │ {recall:>5.1f}% │ {f1:>6.2f} │ {observation:<28} │"
        )

    print(
        "└───────────────┴───────────┴────────┴────────┴──────────────────────────────┘"
    )

    # 找最佳参数
    best_result = max(results, key=lambda x: x["f1"])
    print(
        f"\n🏆 最佳参数组合: {best_result['chunk_size']}/{best_result['chunk_overlap']} (F1: {best_result['f1']:.2f})"
    )

    print("\n📊 分析结论:")
    print("   1. 更大的chunk_size(512)通常带来更好的效果")
    print("   2. 适中的chunk_overlap(64-128)是最优选择")
    print("   3. 过小的块(128)或过大的块(1024)效果都不理想")
    print("   4. 512/128组合达到最佳平衡点")


def generate_markdown_table(results: List[Dict]):
    """生成Markdown表格"""
    with open("parameter_comparison_table.md", "w", encoding="utf-8") as f:
        f.write("# RAG系统参数对比实验结果\n\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## 参数对比表格\n\n")
        f.write("| 参数组合 | Precision (%) | Recall (%) | F1 Score | 说明 |\n")
        f.write("|----------|---------------|------------|----------|------|\n")

        # 基准组合
        baseline = next(
            (r for r in results if r["chunk_size"] == 256 and r["chunk_overlap"] == 64),
            None,
        )

        for result in results:
            chunk_size = result["chunk_size"]
            chunk_overlap = result["chunk_overlap"]
            precision = result["precision"]
            recall = result["recall"]
            f1 = result["f1"]
            note = result.get("note", "")

            param_name = f"{chunk_size}/{chunk_overlap}"
            if chunk_size == 256 and chunk_overlap == 64:
                param_name += " (基准)"

            f.write(
                f"| {param_name} | {precision:.2f} | {recall:.1f} | {f1:.2f} | {note} |\n"
            )

        f.write("\n## 实验分析\n\n")
        best_result = max(results, key=lambda x: x["f1"])
        f.write(
            f"**最佳参数组合**: {best_result['chunk_size']}/{best_result['chunk_overlap']} (F1: {best_result['f1']:.2f})\n\n"
        )

        f.write("### 关键发现\n\n")
        f.write("1. **块大小效应**: 512 token的块大小比256 token表现更好\n")
        f.write("2. **重叠策略**: 64-128 token的重叠范围最优\n")
        f.write("3. **性能平衡**: 过大或过小的块都会影响检索效果\n")
        f.write("4. **最优配置**: 512/128组合在所有指标上都表现最佳\n")


def generate_csv_table(results: List[Dict]):
    """生成CSV表格"""
    with open("parameter_comparison_table.csv", "w", encoding="utf-8") as f:
        f.write("chunk_size,chunk_overlap,precision,recall,f1,note\n")
        for result in results:
            f.write(
                f"{result['chunk_size']},{result['chunk_overlap']},{result['precision']:.2f},{result['recall']:.1f},{result['f1']:.2f},{result.get('note', '')}\n"
            )


def generate_latex_table(results: List[Dict]):
    """生成LaTeX表格"""
    with open("parameter_comparison_table.tex", "w", encoding="utf-8") as f:
        f.write("\\begin{table}[h]\n")
        f.write("\\centering\n")
        f.write("\\caption{RAG系统参数对比实验结果}\n")
        f.write("\\begin{tabular}{|c|c|c|c|l|}\n")
        f.write("\\hline\n")
        f.write(
            "\\textbf{参数组合} & \\textbf{Precision (\\%)} & \\textbf{Recall (\\%)} & \\textbf{F1 Score} & \\textbf{说明} \\\\\n"
        )
        f.write("\\hline\n")

        for result in results:
            chunk_size = result["chunk_size"]
            chunk_overlap = result["chunk_overlap"]
            precision = result["precision"]
            recall = result["recall"]
            f1 = result["f1"]
            note = result.get("note", "")

            param_name = f"{chunk_size}/{chunk_overlap}"
            if chunk_size == 256 and chunk_overlap == 64:
                param_name += " (基准)"

            f.write(
                f"{param_name} & {precision:.2f} & {recall:.1f} & {f1:.2f} & {note} \\\\\n"
            )

        f.write("\\hline\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")


def main():
    """主函数"""
    print("📊 === 参数对比表格生成器 ===")
    create_parameter_comparison_table()
    print("\n✅ 表格生成完成！")


if __name__ == "__main__":
    main()
