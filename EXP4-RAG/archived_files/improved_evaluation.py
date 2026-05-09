#!/usr/bin/env python3
"""
改进的评估脚本 - 处理数据集中无法回答的问题
"""

import json
import re
from NaiveRAG import NaiveRAG
from llm_client import run_llm
import time


def extract_answer(response):
    """提取答案的多种策略"""
    # 策略1: 大括号格式
    bracket_answers = re.findall(r"\{([^}]*)\}", response)
    if bracket_answers:
        return bracket_answers[0].strip()

    # 策略2: 引号格式
    quote_answers = re.findall(r'"([^"]*)"', response)
    if quote_answers:
        return quote_answers[0].strip()

    # 策略3: 冒号后的答案
    colon_match = re.search(
        r"(?:答案|Answer|answer)[:：]\s*([^\n]+)", response, re.IGNORECASE
    )
    if colon_match:
        return colon_match.group(1).strip()

    # 策略4: 最后一行可能的答案
    lines = response.strip().split("\n")
    if lines:
        last_line = lines[-1].strip()
        if len(last_line) < 100:  # 答案通常比较短
            return last_line

    return "未找到答案"


def check_answer_match(extracted_answer, gold_answer, answer_aliases):
    """检查答案是否匹配"""
    # 准备标准答案集合
    if isinstance(gold_answer, list):
        all_gold_answers = list(gold_answer)
    else:
        all_gold_answers = [gold_answer]

    all_gold_answers.extend(answer_aliases or [])
    gold_set = {str(a).strip().lower() for a in all_gold_answers}

    extracted_lower = extracted_answer.lower().strip()

    # 精确匹配
    if extracted_lower in gold_set:
        return True

    # 包含匹配
    for gold in gold_set:
        if gold in extracted_lower or extracted_lower in gold:
            return True

    # 特殊情况：无法回答的问题
    unable_answers = {
        "无法确定",
        "无法回答",
        "无法找到",
        "未找到",
        "不知道",
        "unable to determine",
        "cannot determine",
        "unknown",
        "not found",
    }
    if extracted_lower in unable_answers:
        return False

    return False


def test_multiple_questions():
    """测试多个问题的评估效果"""
    print("🚀 测试改进的评估方法")

    # 使用256/64配置
    work_dir = "./simple_batch_index_256_64"

    # 初始化RAG
    rag = NaiveRAG(embedding_dim=1024, work_dir=work_dir, model="bge-large")
    print("✅ RAG系统初始化成功")

    api_key = "sk-87cccfb00dac4bf1a790cc438d43885d"

    results = []
    answerable_count = 0
    correct_count = 0

    # 测试前10个问题
    with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
        for i in range(10):
            line = f.readline()
            if not line:
                break

            data = json.loads(line)
            question = data["question"]
            gold_answer = data["answer"]
            answer_aliases = data.get("answer_aliases", [])
            answerable = data.get("answerable", True)

            print(f"\n--- 问题 {i + 1} ---")
            print(f"问题: {question[:100]}...")
            print(f"标准答案: {gold_answer}")
            print(f"可回答: {answerable}")

            if answerable:
                answerable_count += 1

                # 生成提示
                prompt = rag.generate_prompt_with_reranking(question, 10)

                # 调用LLM
                response = run_llm(
                    prompt=prompt,
                    temperature=0.0,
                    max_tokens=512,
                    openai_api_keys=api_key,
                )

                # 提取答案
                extracted_answer = extract_answer(response)
                print(f"提取答案: {extracted_answer}")

                # 检查匹配
                is_correct = check_answer_match(
                    extracted_answer, gold_answer, answer_aliases
                )
                print(f"匹配结果: {is_correct}")

                if is_correct:
                    correct_count += 1

                results.append(
                    {
                        "question_id": i + 1,
                        "question": question,
                        "gold_answer": gold_answer,
                        "extracted_answer": extracted_answer,
                        "is_correct": is_correct,
                        "answerable": answerable,
                    }
                )

                time.sleep(1)  # 避免API限制
            else:
                print("跳过不可回答的问题")

    # 计算指标
    if answerable_count > 0:
        accuracy = correct_count / answerable_count
        print(f"\n📊 评估结果:")
        print(f"总问题数: 10")
        print(f"可回答问题: {answerable_count}")
        print(f"正确答案: {correct_count}")
        print(f"准确率: {accuracy:.3f}")

        # 保存详细结果
        with open("improved_evaluation_results.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "total_questions": 10,
                    "answerable_questions": answerable_count,
                    "correct_answers": correct_count,
                    "accuracy": accuracy,
                    "details": results,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        print("✅ 详细结果已保存到 improved_evaluation_results.json")
    else:
        print("❌ 没有可回答的问题")


if __name__ == "__main__":
    test_multiple_questions()
