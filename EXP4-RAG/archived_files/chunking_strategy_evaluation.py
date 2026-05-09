#!/usr/bin/env python3
"""
批处理索引评估脚本 - 适配课程要求
使用预构建的批处理索引进行E2E评估，避免Ollama依赖问题
"""

import json
import re
import os
from NaiveRAG import NaiveRAG
from llm_client import run_llm


def evaluate_with_prebuilt_index(work_dir: str, label: str, max_questions: int = 100):
    """使用预构建索引进行评估"""
    print(f"\n🔄 评估配置: {label}")
    print(f"📂 工作目录: {work_dir}")

    # 检查索引是否存在
    index_file = f"{work_dir}/index.bin"
    if not os.path.exists(index_file):
        print(f"❌ 索引不存在: {index_file}")
        return None

    try:
        # 初始化RAG系统
        rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")
        print(f"✅ RAG系统初始化成功")
        print(f"📊 索引大小: {len(rag.vector_store.labels)} 个文档")

        # 评估指标
        total = 0
        correct = 0
        retrieved = 0
        relevant = 0

        # 加载测试数据
        with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_questions:
                    break

                data = json.loads(line)
                question = data["question"]
                gold_answer = data["answer"]
                answer_aliases = data.get("answer_aliases", [])

                # 生成提示（使用重排序功能）
                try:
                    prompt = rag.generate_prompt_with_reranking(question, 10)
                except:
                    # 如果重排序失败，使用标准提示
                    prompt = rag.generate_prompt(question, top_k=5)

                # 使用LLM生成答案
                try:
                    response = run_llm(
                        prompt, 0.0, 4096, "sk-87cccfb00dac4bf1a790cc438d43885d"
                    )
                except Exception as e:
                    print(f"❌ LLM调用失败: {e}")
                    response = "{I don't know}"

                total += 1

                # 处理答案
                if isinstance(gold_answer, list):
                    all_gold_answers = list(gold_answer)
                else:
                    all_gold_answers = [gold_answer]

                all_gold_answers.extend(answer_aliases)
                relevant += len(all_gold_answers)

                gold_set = {str(a).strip().lower() for a in all_gold_answers}

                # 从响应中提取答案
                answers = re.findall(r"\{([^}]*)\}", response)
                if answers:
                    response_answers = [
                        ans.strip().lower() for ans in answers[0].split(",")
                    ]
                    response_set = set(response_answers)
                else:
                    response_set = set()

                retrieved += len(response_set)
                correct += len(gold_set & response_set)

                # 显示进度
                if i % 10 == 0:
                    print(f"   📊 进度: {i}/{max_questions}")

        # 计算指标
        precision = correct / retrieved if retrieved > 0 else 0.0
        recall = correct / relevant if relevant > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        result = {
            "label": label,
            "work_dir": work_dir,
            "total": total,
            "correct": correct,
            "retrieved": retrieved,
            "relevant": relevant,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

        print(f"\n📊 {label} 评估结果:")
        print(f"   总问题数: {total}")
        print(f"   正确答案: {correct}")
        print(f"   精确率: {precision:.4f}")
        print(f"   召回率: {recall:.4f}")
        print(f"   F1分数: {f1:.4f}")

        return result

    except Exception as e:
        print(f"❌ 评估失败: {e}")
        return None


def main():
    """主评估函数"""
    print("🚀 === 批处理索引E2E评估 ===")
    print("📋 基于课程要求进行分块策略探索")
    print()

    # 定义测试配置（对应加分任务1：分块策略探索）
    test_configs = [
        ("./simple_batch_index_256_64", "256/64 (基准)"),
        ("./simple_batch_index_512_64", "512/64 (大分块)"),
        ("./simple_batch_index_128_32", "128/32 (小分块)"),
    ]

    results = []

    # 逐个评估配置
    for work_dir, label in test_configs:
        result = evaluate_with_prebuilt_index(work_dir, label, max_questions=100)
        if result:
            results.append(result)

    # 显示对比结果
    if results:
        print("\n" + "=" * 70)
        print("📊 === 分块策略对比结果 ===")
        print("=" * 70)

        print(f"{'配置':<15} {'精确率':<8} {'召回率':<8} {'F1分数':<8} {'正确数':<8}")
        print("-" * 70)

        # 按F1分数排序
        results.sort(key=lambda x: x["f1"], reverse=True)

        for result in results:
            print(
                f"{result['label']:<15} {result['precision']:<8.4f} {result['recall']:<8.4f} {result['f1']:<8.4f} {result['correct']:<8}"
            )

        print("-" * 70)

        # 显示最佳配置
        best_result = results[0]
        print(f"\n🥇 最佳配置: {best_result['label']}")
        print(f"   🎯 F1分数: {best_result['f1']:.4f}")
        print(
            f"   ✅ 正确率: {best_result['correct']}/{best_result['total']} = {best_result['correct'] / best_result['total']:.1%}"
        )

        # 保存结果
        try:
            with open(
                "chunking_strategy_evaluation_results.json", "w", encoding="utf-8"
            ) as f:
                json.dump(
                    {
                        "evaluation_type": "分块策略探索",
                        "max_questions": 100,
                        "results": results,
                        "best_config": best_result["label"],
                    },
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
            print(f"\n💾 结果已保存到: chunking_strategy_evaluation_results.json")
        except Exception as e:
            print(f"❌ 保存结果失败: {e}")

    else:
        print("❌ 没有成功的评估结果")

    print("\n🎉 === 评估完成 ===")


if __name__ == "__main__":
    main()
