#!/usr/bin/env python3
"""
优化的参数对比实验：
1. 先一次性构建所有参数组合的索引
2. 然后并发进行评估，避免重复构建索引
"""

import json
import time
import sys
import re
import os
from typing import Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
from NaiveRAG import NaiveRAG, LocalSentenceSplitter
from llm_client import run_llm


class OptimizedParameterComparisonExperiment:
    """优化的参数对比实验类"""

    def __init__(self):
        self.results = {}
        self.api_key = "sk-87cccfb00dac4bf1a790cc438d43885d"
        self.max_workers = 3  # 控制并发数

    def run_optimized_comparison(self, max_questions: int = 50):
        """运行优化的参数对比实验"""
        print("🚀 === 优化参数对比实验 ===")
        print(f"📊 测试前{max_questions}个问题")
        print("⚡ 优化策略：预构建索引 + 并发评估")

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

        # 第一步：预构建所有索引（串行，但只做一次）
        print("\n🏗️ === 第一步：预构建所有索引 ===")
        self._prebuild_all_indices(param_combinations)

        # 第二步：加载测试数据
        print("\n📖 === 第二步：加载测试数据 ===")
        with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
            questions_data = []
            for i, line in enumerate(f):
                if i >= max_questions:
                    break
                questions_data.append(json.loads(line))
        print(f"✅ 加载完成，共{len(questions_data)}个问题")

        # 第三步：并发评估所有参数组合
        print("\n⚡ === 第三步：并发评估 ===")
        start_time = time.time()
        self._run_concurrent_evaluations(
            param_combinations, questions_data, max_questions
        )

        total_time = time.time() - start_time
        print(f"\n⏱️ 评估总耗时: {total_time:.1f}秒 ({total_time / 60:.1f}分钟)")

        # 生成结果
        self._generate_comparison_table()
        self._save_detailed_results(max_questions)

    def _prebuild_all_indices(self, param_combinations):
        """预构建所有参数组合的索引"""
        print("🔧 开始预构建所有索引...")

        # 读取原始文本（只读一次）
        with open("./concatenated_paragraphs.txt", "r", encoding="utf-8") as f:
            text_list = f.readlines()
        print(f"📚 读取{len(text_list)}个原始段落")

        for i, (chunk_size, chunk_overlap, label) in enumerate(param_combinations, 1):
            print(f"\n🏗️ 构建索引 {i}/{len(param_combinations)}: {label}")

            work_dir = f"./index_{chunk_size}_{chunk_overlap}"

            # 检查是否已存在索引
            if os.path.exists(f"{work_dir}/index.bin"):
                print("   ✅ 索引已存在，跳过构建")
                continue

            try:
                # 分块
                print(
                    f"   📝 分块处理 (chunk_size={chunk_size}, overlap={chunk_overlap})"
                )
                splitter = LocalSentenceSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                texts = []
                for item in text_list:
                    chunks = splitter.split_text(item.strip())
                    texts.extend(chunks)

                print(f"   📊 生成{len(texts)}个文本块")

                # 构建索引
                print("   🔨 构建向量索引...")
                rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")
                rag.build_index(texts)

                print(f"   ✅ 索引构建完成: {work_dir}")

            except Exception as e:
                print(f"   ❌ 索引构建失败: {e}")

        print("\n🎉 所有索引预构建完成！")

    def _run_concurrent_evaluations(
        self, param_combinations, questions_data, max_questions
    ):
        """并发评估所有参数组合"""
        print(f"🚀 开始并发评估 (max_workers={self.max_workers})")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有评估任务
            eval_futures = {}
            for chunk_size, chunk_overlap, label in param_combinations:
                future = executor.submit(
                    self._evaluate_with_prebuilt_index,
                    questions_data,
                    chunk_size,
                    chunk_overlap,
                    label,
                    max_questions,
                )
                eval_futures[future] = (chunk_size, chunk_overlap, label)

            # 收集评估结果
            for future in as_completed(eval_futures):
                chunk_size, chunk_overlap, label = eval_futures[future]
                try:
                    result = future.result()
                    self.results[label] = result

                    # 实时显示结果
                    print(f"\n🎯 {label} 完成:")
                    print(f"   Total: {result['total']}")
                    print(f"   Correct: {result['correct']}")
                    print(f"   Precision: {result['precision']:.4f}")
                    print(f"   Recall: {result['recall']:.4f}")
                    print(f"   F1: {result['f1']:.4f}")

                except Exception as e:
                    print(f"   ❌ 评估失败: {label} - {e}")
                    self.results[label] = {
                        "total": 0,
                        "correct": 0,
                        "precision": 0,
                        "recall": 0,
                        "f1": 0,
                        "error": str(e),
                        "chunk_size": chunk_size,
                        "overlap": chunk_overlap,
                    }

    def _evaluate_with_prebuilt_index(
        self,
        questions_data: List,
        chunk_size: int,
        chunk_overlap: int,
        label: str,
        max_questions: int = 100,
    ) -> Dict:
        """使用预构建的索引进行评估"""
        work_dir = f"./index_{chunk_size}_{chunk_overlap}"

        # 初始化RAG系统（直接加载预构建的索引）
        rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")

        total = 0
        correct = 0
        retrieved = 0
        relevant = 0

        print(f"   📝 开始评估 {label}...")

        for i, data in enumerate(questions_data):
            if i >= max_questions:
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
                # 生成提示并获取回答（禁用HyDE以提升速度）
                prompt = rag.generate_prompt(question, 10)
                response = run_llm(prompt, 0.0, 4096, self.api_key)

                # 提取答案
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

                # 进度提示
                if (i + 1) % 10 == 0:
                    print(f"     {label}: {i + 1}/{max_questions} 完成")

            except Exception as e:
                print(f"     ⚠️ {label} 问题{i + 1}处理失败: {e}")
                total += 1
                relevant += len(gold_set)

        # 计算指标
        precision = correct / retrieved if retrieved > 0 else 0.0
        recall = correct / relevant if relevant > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "total": total,
            "correct": correct,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "retrieved": retrieved,
            "relevant": relevant,
            "chunk_size": chunk_size,
            "overlap": chunk_overlap,
        }

    def _generate_comparison_table(self):
        """生成对比表格"""
        print("\n📊 === 参数对比结果表格 ===")
        print()

        # 表头
        header = f"{'参数组':<15} {'Total':<8} {'Correct':<8} {'Precision':<12} {'Recall':<10} {'F1':<10} {'现象':<15}"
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
                    f"{label:<15} {'ERR':<8} {'ERR':<8} {'ERR':<12} {'ERR':<10} {'ERR':<10} {'错误':<15}"
                )
            else:
                total = result["total"]
                correct = result["correct"]
                precision = result["precision"]
                recall = result["recall"]
                f1 = result["f1"]

                # 现象分析
                phenomenon = []
                if f1 > 0.06:
                    phenomenon.append("优秀")
                elif f1 > 0.04:
                    phenomenon.append("良好")
                elif f1 > 0.02:
                    phenomenon.append("一般")
                else:
                    phenomenon.append("较差")

                # 添加改进指示
                if baseline_f1 > 0 and label != "256/64 (基准)":
                    improvement = f1 - baseline_f1
                    if improvement > 0.005:
                        phenomenon.append("⬆️")
                    elif improvement < -0.005:
                        phenomenon.append("⬇️")

                phenomenon_str = " ".join(phenomenon)

                print(
                    f"{label:<15} {total:<8} {correct:<8} {precision:<12.4f} {recall:<10.4f} {f1:<10.4f} {phenomenon_str:<15}"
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

        print(f"🏆 最佳配置: {best_config[0]}")
        print(f"   Total: {best_config[1]['total']}")
        print(f"   Correct: {best_config[1]['correct']}")
        print(f"   Precision: {best_config[1]['precision']:.4f}")
        print(f"   Recall: {best_config[1]['recall']:.4f}")
        print(f"   F1: {best_config[1]['f1']:.4f}")

        print(f"\n📉 最差配置: {worst_config[0]} (F1={worst_config[1]['f1']:.4f})")

        # 分析趋势
        print("\n💡 优化建议:")

        # 分析不同分块大小的表现
        size_performance = {}
        for label, result in valid_results.items():
            if "error" not in result:
                size = result["chunk_size"]
                if size not in size_performance:
                    size_performance[size] = []
                size_performance[size].append(result["f1"])

        if size_performance:
            best_size = max(
                size_performance.items(), key=lambda x: sum(x[1]) / len(x[1])
            )
            print(
                f"   📏 推荐分块大小: {best_size[0]} (平均F1={sum(best_size[1]) / len(best_size[1]):.4f})"
            )

    def _save_detailed_results(self, max_questions: int):
        """保存详细结果"""
        output = {
            "experiment_type": "optimized_parameter_comparison",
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

        filename = f"optimized_parameter_comparison_results_{max_questions}q.json"
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f"\n💾 详细结果已保存到: {filename}")


def main():
    """主函数"""
    max_q = int(sys.argv[1]) if len(sys.argv) > 1 else 50

    print("🚀 === 优化参数对比实验 ===")
    print(f"📊 将测试 {max_q} 个问题")
    print("⚡ 优化策略：预构建索引 + 并发评估")
    print("⏱️ 预计大幅减少运行时间！")
    print()

    experiment = OptimizedParameterComparisonExperiment()
    experiment.run_optimized_comparison(max_q)


if __name__ == "__main__":
    main()
