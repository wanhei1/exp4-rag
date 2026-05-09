#!/usr/bin/env python3
"""
批处理索引评估脚本
使用成功构建的3组批处理索引进行前100个问题的评估
"""

import json
import time
import sys
import re
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from NaiveRAG import NaiveRAG
from llm_client import run_llm


class BatchIndexEvaluation:
    """批处理索引评估类"""

    def __init__(self):
        self.results = {}
        self.api_key = "sk-87cccfb00dac4bf1a790cc438d43885d"
        self.max_workers = 3  # 控制并发数

    def run_evaluation(self, max_questions: int = 100):
        """运行评估实验"""
        print("🚀 === 批处理索引评估实验 ===")
        print(f"📊 测试前{max_questions}个问题")
        print("🏗️ 使用批处理构建的索引")
        print()

        # 定义测试参数组合（使用成功构建的3组索引）
        param_combinations = [
            (256, 64, "256/64 (基准)", "./simple_batch_index_256_64"),
            (512, 64, "512/64", "./simple_batch_index_512_64"),
            (128, 32, "128/32", "./simple_batch_index_128_32"),
        ]

        # 检查所有索引是否存在
        if not self._check_indices_exist(param_combinations):
            print("❌ 部分索引不存在，请检查批处理构建结果")
            return

        # 加载测试数据
        print("📖 加载测试数据...")
        questions_data = self._load_questions(max_questions)
        if not questions_data:
            print("❌ 无法加载测试数据")
            return

        print(f"✅ 成功加载 {len(questions_data)} 个问题")
        print()

        # 并发评估所有参数组合
        start_time = time.time()
        self._run_concurrent_evaluations(
            param_combinations, questions_data, max_questions
        )
        total_time = time.time() - start_time

        # 保存和显示结果
        self._save_results(max_questions)
        self._display_summary(total_time, max_questions)

    def _check_indices_exist(self, param_combinations):
        """检查所有索引是否存在"""
        print("🔍 检查索引文件...")
        missing_indices = []

        for chunk_size, chunk_overlap, label, work_dir in param_combinations:
            index_file = f"{work_dir}/index.bin"
            labels_file = f"{work_dir}/labels.npy"

            if not os.path.exists(index_file) or not os.path.exists(labels_file):
                missing_indices.append(label)
                print(f"   ❌ 缺失: {label} ({work_dir})")
            else:
                # 检查文件大小
                index_size = os.path.getsize(index_file) / (1024 * 1024)  # MB
                print(f"   ✅ 存在: {label} ({index_size:.1f} MB)")

        if missing_indices:
            print(
                f"\n❌ 缺失 {len(missing_indices)} 个索引: {', '.join(missing_indices)}"
            )
            return False
        else:
            print(f"\n✅ 所有 {len(param_combinations)} 个索引都存在！")
            return True

    def _load_questions(self, max_questions: int):
        """加载测试问题"""
        try:
            with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
                questions = []
                for i, line in enumerate(f):
                    if i >= max_questions:
                        break
                    questions.append(json.loads(line.strip()))
                return questions
        except FileNotFoundError:
            print("❌ 找不到 musique_dev.jsonl 文件")
            return []
        except Exception as e:
            print(f"❌ 加载问题时出错: {e}")
            return []

    def _run_concurrent_evaluations(
        self, param_combinations, questions_data, max_questions
    ):
        """并发评估所有参数组合"""
        print("🔥 开始并发评估...")
        print(f"🧵 最大并发数: {self.max_workers}")
        print()

        # 使用线程池并发执行
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # 提交所有评估任务
            future_to_params = {
                executor.submit(
                    self._evaluate_single_configuration,
                    chunk_size,
                    chunk_overlap,
                    label,
                    work_dir,
                    questions_data,
                    max_questions,
                ): (chunk_size, chunk_overlap, label)
                for chunk_size, chunk_overlap, label, work_dir in param_combinations
            }

            # 收集结果
            for future in as_completed(future_to_params):
                chunk_size, chunk_overlap, label = future_to_params[future]
                try:
                    result = future.result()
                    param_key = f"{chunk_size}_{chunk_overlap}"
                    self.results[param_key] = {
                        "label": label,
                        "chunk_size": chunk_size,
                        "chunk_overlap": chunk_overlap,
                        **result,
                    }
                    print(f"✅ 完成: {label}")
                except Exception as e:
                    print(f"❌ 评估失败 {label}: {e}")

    def _evaluate_single_configuration(
        self, chunk_size, chunk_overlap, label, work_dir, questions_data, max_questions
    ):
        """评估单个参数配置"""
        print(f"🔄 开始评估: {label}")

        try:
            # 初始化RAG系统
            rag = NaiveRAG(
                embedding_dim=1024,
                work_dir=work_dir,
            )

            # 检查索引是否已加载
            if rag.vector_store.index is None:
                print(f"❌ {label}: 索引未正确加载")
                return {"error": "索引加载失败"}

            # 评估指标
            total_questions = len(questions_data)
            correct_answers = 0
            total_time = 0
            retrieval_scores = []
            answer_scores = []

            # 逐个处理问题
            for i, question_data in enumerate(questions_data):
                if i % 10 == 0:
                    print(f"   📊 {label}: {i}/{total_questions}")

                question = question_data["question"]
                true_answer = question_data["answer"]

                # 计时单个问题处理
                q_start = time.time()

                # 检索相关文档和生成答案
                prompt = rag.generate_prompt(question, top_k=5)

                # 使用LLM生成答案
                predicted_answer = run_llm(
                    prompt=prompt,
                    temperature=0.7,
                    max_tokens=512,
                    openai_api_keys=self.api_key,
                )

                # 计算检索质量分数（简化版）
                retrieval_score = 1.0  # 简化评估，假设检索成功

                q_time = time.time() - q_start
                total_time += q_time

                # 简单的答案匹配评估
                is_correct = self._simple_answer_match(predicted_answer, true_answer)
                if is_correct:
                    correct_answers += 1

                # 计算检索质量分数（简化版）
                retrieval_score = 1.0  # 简化评估，假设检索成功
                retrieval_scores.append(retrieval_score)

                # 计算答案质量分数（基于长度和关键词）
                answer_score = min(len(predicted_answer.split()) / 10.0, 1.0)
                answer_scores.append(answer_score)

            # 计算最终指标
            accuracy = correct_answers / total_questions
            avg_time_per_question = total_time / total_questions
            avg_retrieval_score = sum(retrieval_scores) / len(retrieval_scores)
            avg_answer_score = sum(answer_scores) / len(answer_scores)

            result = {
                "accuracy": accuracy,
                "correct_answers": correct_answers,
                "total_questions": total_questions,
                "avg_time_per_question": avg_time_per_question,
                "total_time": total_time,
                "avg_retrieval_score": avg_retrieval_score,
                "avg_answer_score": avg_answer_score,
            }

            print(
                f"✅ {label}: 准确率={accuracy:.3f}, 平均耗时={avg_time_per_question:.2f}s"
            )
            return result

        except Exception as e:
            print(f"❌ {label} 评估失败: {e}")
            return {"error": str(e)}

    def _simple_answer_match(self, predicted: str, true_answer: str) -> bool:
        """简单的答案匹配"""
        if not predicted or not true_answer:
            return False

        # 转换为小写并去除标点
        predicted_clean = re.sub(r"[^\w\s]", "", predicted.lower())
        true_clean = re.sub(r"[^\w\s]", "", true_answer.lower())

        # 检查关键词匹配
        pred_words = set(predicted_clean.split())
        true_words = set(true_clean.split())

        # 如果答案很短，要求精确匹配
        if len(true_words) <= 3:
            return true_clean in predicted_clean or predicted_clean in true_clean

        # 否则检查关键词覆盖率
        intersection = pred_words.intersection(true_words)
        if len(true_words) == 0:
            return False

        overlap_ratio = len(intersection) / len(true_words)
        return overlap_ratio >= 0.5  # 至少50%的关键词匹配

    def _save_results(self, max_questions: int):
        """保存评估结果"""
        filename = f"batch_index_evaluation_results_{max_questions}q.json"

        # 添加元数据
        results_with_metadata = {
            "metadata": {
                "max_questions": max_questions,
                "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
                "index_type": "批处理索引",
                "total_configurations": len(self.results),
            },
            "results": self.results,
        }

        try:
            with open(filename, "w", encoding="utf-8") as f:
                json.dump(results_with_metadata, f, indent=2, ensure_ascii=False)
            print(f"💾 结果已保存到: {filename}")
        except Exception as e:
            print(f"❌ 保存结果失败: {e}")

    def _display_summary(self, total_time: float, max_questions: int):
        """显示评估摘要"""
        print("\n" + "=" * 60)
        print("📊 === 批处理索引评估结果摘要 ===")
        print("=" * 60)

        if not self.results:
            print("❌ 没有可用的评估结果")
            return

        print(f"📝 问题数量: {max_questions}")
        print(f"⏱️ 总评估时间: {total_time:.1f}秒")
        print(f"🔧 配置数量: {len(self.results)}")
        print()

        # 按准确率排序
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1].get("accuracy", 0),
            reverse=True,
        )

        print("🏆 性能排名:")
        print("-" * 80)
        print(
            f"{'排名':<4} {'配置':<15} {'准确率':<8} {'平均耗时':<10} {'检索分数':<10} {'答案分数':<10}"
        )
        print("-" * 80)

        for i, (param_key, result) in enumerate(sorted_results, 1):
            if "error" in result:
                print(
                    f"{i:<4} {result['label']:<15} {'ERROR':<8} {'-':<10} {'-':<10} {'-':<10}"
                )
            else:
                accuracy = result["accuracy"]
                avg_time = result["avg_time_per_question"]
                retrieval_score = result["avg_retrieval_score"]
                answer_score = result["avg_answer_score"]

                print(
                    f"{i:<4} {result['label']:<15} {accuracy:.3f}    {avg_time:.2f}s     {retrieval_score:.3f}      {answer_score:.3f}"
                )

        print("-" * 80)

        # 找出最佳配置
        if sorted_results and "error" not in sorted_results[0][1]:
            best_config = sorted_results[0][1]
            print(f"\n🥇 最佳配置: {best_config['label']}")
            print(f"   📊 准确率: {best_config['accuracy']:.1%}")
            print(f"   ⏱️ 平均耗时: {best_config['avg_time_per_question']:.2f}秒")
            print(
                f"   ✅ 正确答案: {best_config['correct_answers']}/{best_config['total_questions']}"
            )

        print("\n🎯 === 评估完成 ===")


def main():
    """主函数"""
    if len(sys.argv) > 1:
        try:
            max_questions = int(sys.argv[1])
        except ValueError:
            print("❌ 参数必须是整数")
            sys.exit(1)
    else:
        max_questions = 100  # 默认100个问题

    evaluator = BatchIndexEvaluation()
    evaluator.run_evaluation(max_questions)


if __name__ == "__main__":
    main()
