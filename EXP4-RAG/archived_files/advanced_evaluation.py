#!/usr/bin/env python3
"""
高级RAG评估：测试所有改进功能
包括HyDE查询重写、重排序、混合搜索等
"""

import json
import time
from NaiveRAG import NaiveRAG
from llm_client import run_llm


def rewrite_query_hyde(question):
    """
    HyDE风格查询重写：生成假设答案文档来改善检索效果
    """
    hyde_prompt = f"""
Based on the question below, please write a detailed passage that would contain the answer to this question. 
The passage should be factual, comprehensive, and written in an encyclopedic style.

Question: {question}

Write a detailed passage (2-3 sentences) that answers this question:
"""

    try:
        hypothetical_doc = run_llm(
            hyde_prompt, 0.1, 512, "sk-87cccfb00dac4bf1a790cc438d43885d"
        )

        if hypothetical_doc and len(hypothetical_doc.strip()) > 20:
            return hypothetical_doc.strip()
        else:
            return question

    except Exception as e:
        print(f"[HyDE] 错误: {e}")
        return question


def advanced_evaluation(max_questions=20):
    """
    运行高级RAG评估，比较不同方法的效果
    """
    print("🚀 === 高级RAG评估实验 ===")
    print(f"📊 评估前{max_questions}个问题，比较不同方法")

    # 初始化RAG系统
    rag = NaiveRAG(
        embedding_dim=1024,
        work_dir="./work_dir",
        model="bge-large",
    )

    # 存储不同方法的结果
    results = {
        "baseline": {"correct": 0, "total": 0, "retrieved": 0, "relevant": 0},
        "hyde": {"correct": 0, "total": 0, "retrieved": 0, "relevant": 0},
        "reranking": {"correct": 0, "total": 0, "retrieved": 0, "relevant": 0},
        "hybrid": {"correct": 0, "total": 0, "retrieved": 0, "relevant": 0},
    }

    print("\n📖 加载测试数据...")
    with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
        questions_data = []
        for i, line in enumerate(f):
            if i >= max_questions:
                break
            questions_data.append(json.loads(line))

    print(f"✅ 加载完成，共{len(questions_data)}个问题")

    for i, data in enumerate(questions_data):
        question = data["question"]
        gold_answer = data["answer"]
        answer_aliases = data.get("answer_aliases", [])

        print(f"\n🔍 问题 {i + 1}/{len(questions_data)}: {question[:60]}...")

        # 准备标准答案集
        if isinstance(gold_answer, list):
            all_gold_answers = list(gold_answer)
        else:
            all_gold_answers = [gold_answer]
        all_gold_answers.extend(answer_aliases)
        gold_set = {str(a).strip().lower() for a in all_gold_answers}

        # 方法1: 基线方法
        print("   📝 基线方法...")
        try:
            baseline_prompt = rag.generate_prompt(question, 10)
            baseline_response = run_llm(
                baseline_prompt, 0.0, 4096, "sk-87cccfb00dac4bf1a790cc438d43885d"
            )
            baseline_answers = extract_answers(baseline_response)
            evaluate_response(results["baseline"], gold_set, baseline_answers)
        except Exception as e:
            print(f"     ❌ 基线方法错误: {e}")

        # 方法2: HyDE查询重写
        print("   🧠 HyDE查询重写...")
        try:
            hyde_query = rewrite_query_hyde(question)
            hyde_prompt = rag.generate_prompt(hyde_query, 10)
            hyde_response = run_llm(
                hyde_prompt, 0.0, 4096, "sk-87cccfb00dac4bf1a790cc438d43885d"
            )
            hyde_answers = extract_answers(hyde_response)
            evaluate_response(results["hyde"], gold_set, hyde_answers)
        except Exception as e:
            print(f"     ❌ HyDE方法错误: {e}")

        # 方法3: 重排序
        print("   🔄 重排序方法...")
        try:
            rerank_prompt = rag.generate_prompt_advanced(
                question, 10, use_reranking=True, use_hybrid=False
            )
            rerank_response = run_llm(
                rerank_prompt, 0.0, 4096, "sk-87cccfb00dac4bf1a790cc438d43885d"
            )
            rerank_answers = extract_answers(rerank_response)
            evaluate_response(results["reranking"], gold_set, rerank_answers)
        except Exception as e:
            print(f"     ❌ 重排序方法错误: {e}")

        # 方法4: 混合搜索
        print("   🔀 混合搜索...")
        try:
            hybrid_prompt = rag.generate_prompt_advanced(
                question, 10, use_reranking=False, use_hybrid=True
            )
            hybrid_response = run_llm(
                hybrid_prompt, 0.0, 4096, "sk-87cccfb00dac4bf1a790cc438d43885d"
            )
            hybrid_answers = extract_answers(hybrid_response)
            evaluate_response(results["hybrid"], gold_set, hybrid_answers)
        except Exception as e:
            print(f"     ❌ 混合搜索错误: {e}")

        # 打印中间结果
        if (i + 1) % 5 == 0:
            print_intermediate_results(results, i + 1)

    # 打印最终结果
    print_final_results(results)

    # 保存结果
    save_evaluation_results(results, max_questions)


def extract_answers(response):
    """从响应中提取答案"""
    import re

    answers = re.findall(r"\{([^}]*)\}", response)
    if answers:
        response_answers = [ans.strip().lower() for ans in answers[0].split(",")]
        return set(response_answers)
    return set()


def evaluate_response(result_dict, gold_set, response_set):
    """评估单个响应"""
    result_dict["total"] += 1
    result_dict["retrieved"] += len(response_set)
    result_dict["relevant"] += len(gold_set)
    result_dict["correct"] += len(gold_set & response_set)


def calculate_metrics(result_dict):
    """计算评估指标"""
    correct = result_dict["correct"]
    retrieved = result_dict["retrieved"]
    relevant = result_dict["relevant"]

    precision = correct / retrieved if retrieved > 0 else 0.0
    recall = correct / relevant if relevant > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return precision, recall, f1


def print_intermediate_results(results, num_processed):
    """打印中间结果"""
    print(f"\n📊 === 中间结果 (已处理{num_processed}个问题) ===")
    for method, result in results.items():
        if result["total"] > 0:
            precision, recall, f1 = calculate_metrics(result)
            print(f"   {method:12}: P={precision:.3f}, R={recall:.3f}, F1={f1:.3f}")


def print_final_results(results):
    """打印最终结果"""
    print("\n🎯 === 最终评估结果 ===")
    print(f"{'方法':<12} {'Precision':<10} {'Recall':<10} {'F1':<10} {'改进':<10}")
    print("-" * 60)

    baseline_f1 = 0
    for method, result in results.items():
        if result["total"] > 0:
            precision, recall, f1 = calculate_metrics(result)

            if method == "baseline":
                baseline_f1 = f1
                improvement = "-"
            else:
                improvement = (
                    f"+{(f1 - baseline_f1):.3f}"
                    if f1 > baseline_f1
                    else f"{(f1 - baseline_f1):.3f}"
                )

            print(
                f"{method:<12} {precision:<10.3f} {recall:<10.3f} {f1:<10.3f} {improvement:<10}"
            )


def save_evaluation_results(results, max_questions):
    """保存评估结果"""
    output = {
        "max_questions": max_questions,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": {},
    }

    for method, result in results.items():
        if result["total"] > 0:
            precision, recall, f1 = calculate_metrics(result)
            output["results"][method] = {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "correct": result["correct"],
                "total": result["total"],
                "retrieved": result["retrieved"],
                "relevant": result["relevant"],
            }

    filename = f"advanced_evaluation_results_{max_questions}q.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\n💾 评估结果已保存到: {filename}")


def quick_demo():
    """快速演示不同方法的效果"""
    print("🚀 === 快速演示不同RAG方法 ===")

    rag = NaiveRAG(embedding_dim=1024, work_dir="./work_dir", model="bge-large")

    demo_question = "Who developed the eponymous character from the series that contains Mickey's Safari in Letterland?"

    print(f"📝 演示问题: {demo_question}")

    # 基线方法
    print("\n1️⃣ 基线方法:")
    baseline_prompt = rag.generate_prompt(demo_question, 5)
    print(f"   检索到的上下文长度: {len(baseline_prompt)}")

    # HyDE方法
    print("\n2️⃣ HyDE查询重写:")
    hyde_query = rewrite_query_hyde(demo_question)
    print(f"   重写后的查询: {hyde_query[:100]}...")
    hyde_prompt = rag.generate_prompt(hyde_query, 5)
    print(f"   检索到的上下文长度: {len(hyde_prompt)}")

    # 重排序方法
    print("\n3️⃣ 重排序方法:")
    rerank_prompt = rag.generate_prompt_advanced(demo_question, 5, use_reranking=True)
    print(f"   重排序后的上下文长度: {len(rerank_prompt)}")

    # 混合搜索
    print("\n4️⃣ 混合搜索:")
    hybrid_prompt = rag.generate_prompt_advanced(demo_question, 5, use_hybrid=True)
    print(f"   混合搜索的上下文长度: {len(hybrid_prompt)}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        quick_demo()
    else:
        # 运行完整评估（默认20个问题）
        max_q = int(sys.argv[1]) if len(sys.argv) > 1 else 20
        advanced_evaluation(max_q)
