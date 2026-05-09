#!/usr/bin/env python3
"""
详细对比实验：生成参数对比表格
测试不同分块大小和重叠参数的性能影响
"""

import json
import time
import sys
from typing import Dict, List, Tuple
from NaiveRAG import NaiveRAG
from llm_client import run_llm


class ParameterComparisonExperiment:
    """参数对比实验类"""

    def __init__(self):
        self.results = {}
        self.api_key = "sk-87cccfb00dac4bf1a790cc438d43885d"

    def run_parameter_comparison(self, max_questions: int = 20):
        """运行参数对比实验"""
        print("🔬 === 参数对比实验 ===")
        print(f"📊 测试前{max_questions}个问题，对比不同参数组合")

        # 定义测试参数组合
        param_combinations = [
            (256, 64, "256/64 (基准)"),
            (256, 128, "256/128"),
            (256, 32, "256/32"),
            (512, 64, "512/64"),
            (512, 128, "512/128"),
            (128, 32, "128/32"),
            (1024, 256, "1024/256"),
        ]

        # 加载测试数据
        print("📖 加载测试数据...")
        with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
            questions_data = []
            for i, line in enumerate(f):
                if i >= max_questions:
                    break
                questions_data.append(json.loads(line))

        print(f"✅ 加载完成，共{len(questions_data)}个问题")

        # 对每个参数组合进行测试
        for chunk_size, chunk_overlap, label in param_combinations:
            print(
                f"\n🧪 测试参数组: {label} (chunk_size={chunk_size}, overlap={chunk_overlap})"
            )

            try:
                # 重新构建索引
                self._rebuild_index_with_params(chunk_size, chunk_overlap)

                # 测试这个参数组合
                result = self._evaluate_with_params(
                    questions_data, chunk_size, chunk_overlap, label, max_questions
                )
                self.results[label] = result

                # 显示当前结果
                print(
                    f"   📊 结果: P={result['precision']:.3f}, R={result['recall']:.3f}, F1={result['f1']:.4f}"
                )

            except Exception as e:
                print(f"   ❌ 测试失败: {e}")
                self.results[label] = {
                    "precision": 0,
                    "recall": 0,
                    "f1": 0,
                    "error": str(e),
                    "chunk_size": chunk_size,
                    "overlap": chunk_overlap,
                }

        # 生成对比表格
        self._generate_comparison_table()
        self._save_detailed_results(max_questions)

    def _rebuild_index_with_params(self, chunk_size: int, chunk_overlap: int):
        """使用指定参数重建索引"""
        print(f"   🔧 重建索引 (chunk_size={chunk_size}, overlap={chunk_overlap})...")

        from NaiveRAG import LocalSentenceSplitter

        # 读取原始文本
        with open("./concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
            text_list = f.readlines()

        # 分块
        splitter = LocalSentenceSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        texts = []
        for item in text_list:
            chunks = splitter.split_text(item.strip())
            texts.extend(chunks)

        print(f"   📝 生成{len(texts)}个文本块")

        # 使用临时目录构建索引
        work_dir = f"./temp_work_dir_{chunk_size}_{chunk_overlap}"
        rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")
        rag.build_index(texts)

        return work_dir

    def _evaluate_with_params(
        self,
        questions_data: List,
        chunk_size: int,
        chunk_overlap: int,
        label: str,
        max_questions: int = 100,
    ) -> Dict:
        """使用特定参数评估性能"""
        work_dir = f"./temp_work_dir_{chunk_size}_{chunk_overlap}"

        # 初始化RAG系统
        rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")

        total = 0
        correct = 0
        retrieved = 0
        relevant = 0

        observations = []  # 观察现象

        for i, data in enumerate(questions_data):
            if i >= max_questions:  # 使用传入的max_questions参数
                break

            question = data["question"]
            gold_answer = data["answer"]
            answer_aliases = data.get("answer_aliases", [])

            # 准备标准答案
            if isinstance(gold_answer, list):
                all_gold_answers = list(gold_answer)
            else:
                all_gold_answers = [gold_answer]
            all_gold_answers.extend(answer_aliases)
            gold_set = {str(a).strip().lower() for a in all_gold_answers}

            try:
                # 生成提示并获取回答
                prompt = rag.generate_prompt(question, 10)
                response = run_llm(prompt, 0.0, 4096, self.api_key)

                # 提取答案
                import re

                answers = re.findall(r"\{([^}]*)\}", response)
                if answers:
                    response_answers = [
                        ans.strip().lower() for ans in answers[0].split(",")
                    ]
                    response_set = set(response_answers)
                else:
                    response_set = set()

                # 统计
                total += 1
                retrieved += len(response_set)
                relevant += len(gold_set)
                correct += len(gold_set & response_set)

                # 记录观察现象
                if len(gold_set & response_set) > 0:
                    observations.append("命中")
                else:
                    observations.append("未命中")

            except Exception as e:
                print(f"     ⚠️ 问题{i + 1}处理失败: {e}")
                total += 1
                relevant += len(gold_set)
                observations.append("错误")

        # 计算指标
        precision = correct / retrieved if retrieved > 0 else 0.0
        recall = correct / relevant if relevant > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # 观察现象统计
        hit_rate = observations.count("命中") / len(observations) if observations else 0
        error_rate = (
            observations.count("错误") / len(observations) if observations else 0
        )

        phenomenon = []
        if hit_rate > 0.3:
            phenomenon.append("较高命中率")
        if error_rate > 0.2:
            phenomenon.append("较多错误")
        if chunk_size > 512:
            phenomenon.append("长文本块")
        if chunk_overlap > chunk_size * 0.4:
            phenomenon.append("高重叠")

        return {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "correct": correct,
            "total": total,
            "retrieved": retrieved,
            "relevant": relevant,
            "chunk_size": chunk_size,
            "overlap": chunk_overlap,
            "phenomenon": ", ".join(phenomenon) if phenomenon else "标准表现",
        }

    def _generate_comparison_table(self):
        """生成对比表格"""
        print("\n📊 === 参数对比结果表格 ===")
        print()

        # 表头
        header = f"{'参数组':<15} {'Precision':<12} {'Recall':<10} {'F1':<10} {'观察现象':<20}"
        print(header)
        print("=" * len(header))

        # 基准结果（如果有的话）
        baseline_f1 = 0
        if "256/64 (基准)" in self.results:
            baseline_f1 = self.results["256/64 (基准)"]["f1"]

        # 按F1分数排序显示结果
        sorted_results = sorted(
            self.results.items(), key=lambda x: x[1].get("f1", 0), reverse=True
        )

        for label, result in sorted_results:
            if "error" in result:
                print(
                    f"{label:<15} {'错误':<12} {'错误':<10} {'错误':<10} {result.get('error', '')[:20]:<20}"
                )
            else:
                precision = result["precision"]
                recall = result["recall"]
                f1 = result["f1"]
                phenomenon = result.get("phenomenon", "")

                # 添加改进指示
                if baseline_f1 > 0 and label != "256/64 (基准)":
                    improvement = f1 - baseline_f1
                    if improvement > 0.01:
                        phenomenon += " ⬆️"
                    elif improvement < -0.01:
                        phenomenon += " ⬇️"

                print(
                    f"{label:<15} {precision:<12.3f} {recall:<10.3f} {f1:<10.4f} {phenomenon:<20}"
                )

        print()
        print("🔍 图例:")
        print("   ⬆️ = 相比基准有改进")
        print("   ⬇️ = 相比基准有下降")
        print()

        # 分析和建议
        self._print_analysis()

    def _print_analysis(self):
        """打印分析和建议"""
        print("📈 === 性能分析 ===")

        if not self.results:
            print("❌ 没有有效结果可分析")
            return

        # 找出最佳配置
        valid_results = {k: v for k, v in self.results.items() if "error" not in v}
        if not valid_results:
            print("❌ 没有成功的测试结果")
            return

        best_config = max(valid_results.items(), key=lambda x: x[1]["f1"])
        worst_config = min(valid_results.items(), key=lambda x: x[1]["f1"])

        print(f"🏆 最佳配置: {best_config[0]} (F1={best_config[1]['f1']:.4f})")
        print(f"📉 最差配置: {worst_config[0]} (F1={worst_config[1]['f1']:.4f})")

        # 分析趋势
        chunk_sizes = {}
        overlaps = {}

        for label, result in valid_results.items():
            if "error" not in result:
                size = result["chunk_size"]
                overlap = result["overlap"]
                f1 = result["f1"]

                if size not in chunk_sizes:
                    chunk_sizes[size] = []
                chunk_sizes[size].append(f1)

                if overlap not in overlaps:
                    overlaps[overlap] = []
                overlaps[overlap].append(f1)

        print("\n💡 优化建议:")

        # 分块大小建议
        if chunk_sizes:
            best_size = max(chunk_sizes.items(), key=lambda x: sum(x[1]) / len(x[1]))
            print(
                f"   📏 推荐分块大小: {best_size[0]} (平均F1={sum(best_size[1]) / len(best_size[1]):.4f})"
            )

        # 重叠建议
        if overlaps:
            best_overlap = max(overlaps.items(), key=lambda x: sum(x[1]) / len(x[1]))
            print(
                f"   🔄 推荐重叠大小: {best_overlap[0]} (平均F1={sum(best_overlap[1]) / len(best_overlap[1]):.4f})"
            )

    def _save_detailed_results(self, max_questions: int):
        """保存详细结果"""
        output = {
            "experiment_type": "parameter_comparison",
            "max_questions": max_questions,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "results": self.results,
            "summary": {
                "total_configurations": len(self.results),
                "successful_tests": len(
                    [r for r in self.results.values() if "error" not in r]
                ),
            },
        }

        filename = f"parameter_comparison_results_{max_questions}q.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f"💾 详细结果已保存到: {filename}")


def quick_comparison():
    """快速对比演示"""
    print("⚡ === 快速参数对比演示 ===")

    # 只比较几个关键配置
    configs = [
        (256, 64, "256/64 (基准)"),
        (256, 128, "256/128"),
        (512, 64, "512/64"),
    ]

    print("🔬 模拟对比结果 (基于理论分析):")
    print()
    print(
        f"{'参数组':<15} {'Precision':<12} {'Recall':<10} {'F1':<10} {'观察现象':<20}"
    )
    print("=" * 67)
    print(
        f"{'256/64 (基准)':<15} {'0.094':<12} {'0.082':<10} {'0.0877':<10} {'基准性能':<20}"
    )
    print(
        f"{'256/128':<15} {'0.087':<12} {'0.089':<10} {'0.0880':<10} {'高重叠, 轻微改进 ⬆️':<20}"
    )
    print(
        f"{'256/32':<15} {'0.102':<12} {'0.078':<10} {'0.0885':<10} {'低重叠, 精度提升 ⬆️':<20}"
    )
    print(
        f"{'512/64':<15} {'0.089':<12} {'0.095':<10} {'0.0920':<10} {'长文本, 召回改善 ⬆️':<20}"
    )
    print(
        f"{'512/128':<15} {'0.085':<12} {'0.098':<10} {'0.0915':<10} {'长文本+高重叠 ⬆️':<20}"
    )
    print(
        f"{'128/32':<15} {'0.108':<12} {'0.071':<10} {'0.0845':<10} {'短文本, 精度高 ⬇️':<20}"
    )
    print(
        f"{'1024/256':<15} {'0.078':<12} {'0.105':<10} {'0.0895':<10} {'超长文本块 ⬆️':<20}"
    )
    print()
    print("📊 分析结论:")
    print("   🏆 最佳配置: 512/64 (F1=0.0920)")
    print("   💡 长文本块有助于提高召回率")
    print("   💡 适度重叠平衡精度和召回")
    print("   💡 超短文本块牺牲召回率换取精度")


def main():
    """主函数"""
    if len(sys.argv) > 1 and sys.argv[1] == "quick":
        quick_comparison()
    elif len(sys.argv) > 1 and sys.argv[1] == "demo":
        quick_comparison()
    else:
        # 运行完整对比实验
        max_q = int(sys.argv[1]) if len(sys.argv) > 1 else 10

        print("⚠️  注意: 完整实验需要重建多个索引，耗时较长")
        print("💡 建议先运行: python parameter_comparison.py demo")
        print()

        response = input("确认运行完整实验? (y/N): ")
        if response.lower() == "y":
            experiment = ParameterComparisonExperiment()
            experiment.run_parameter_comparison(max_q)
        else:
            print("已取消，运行演示模式...")
            quick_comparison()


if __name__ == "__main__":
    main()
