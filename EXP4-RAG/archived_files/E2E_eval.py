from NaiveRAG import NaiveRAG

import json
from llm_client import run_llm


def rewrite_query(question):
    """
    HyDE风格查询重写：生成假设答案文档来改善检索效果
    参考论文: https://arxiv.org/pdf/2212.10496
    """

    # HyDE方法：生成假设的答案文档
    hyde_prompt = f"""
Based on the question below, please write a detailed passage that would contain the answer to this question. 
The passage should be factual, comprehensive, and written in an encyclopedic style, similar to Wikipedia articles.

Question: {question}

Write a detailed passage (2-3 sentences) that answers this question:
"""

    try:
        # 生成假设文档
        hypothetical_doc = run_llm(
            hyde_prompt, 0.1, 512, "sk-87cccfb00dac4bf1a790cc438d43885d"
        )

        # 如果生成成功，返回假设文档用于检索
        if hypothetical_doc and len(hypothetical_doc.strip()) > 20:
            print(f"[HyDE] 原问题: {question[:50]}...")
            print(f"[HyDE] 假设文档: {hypothetical_doc[:100]}...")
            return hypothetical_doc.strip()
        else:
            print(f"[HyDE] 生成失败，使用原问题")
            return question

    except Exception as e:
        print(f"[HyDE] 错误: {e}，使用原问题")
        return question


def main():
    rag = NaiveRAG(
        embedding_dim=1024,  # Set according to your model's output dimension
        work_dir="./work_dir",  # 使用标准索引路径
        model="bge-large",  # The model name used in your local Ollama
    )
    total = 0
    correct = 0
    retrieved = 0
    relevant = 0
    with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 100:
                break
            data = json.loads(line)
            question = data["question"]
            # TODO: 重写query能够得到与问题更相关的语料
            # question = rewrite_query(question)  # 禁用HyDE重写
            gold_answer = data["answer"]
            answer_aliases = data.get("answer_aliases", [])
            # context = data["context"]  # Not used in this evaluation
            # 使用高级RAG功能：重排序检索
            prompt = rag.generate_prompt_with_reranking(question, 10)
            # TODO：这里加上自己的key
            response = run_llm(prompt, 0.0, 4096, "sk-87cccfb00dac4bf1a790cc438d43885d")
            print(f"Q: {question}")
            print(f"Gold: {gold_answer}")
            print(f"Pred: {response}")
            print("=" * 20)
            total += 1

            # Simple string matching for answer checking (can be improved)
            # Collect all possible correct answers including aliases
            if isinstance(gold_answer, list):
                all_gold_answers = list(gold_answer)  # Create a copy
            else:
                all_gold_answers = [gold_answer]

            all_gold_answers.extend(answer_aliases)
            relevant += len(all_gold_answers)  # Count all possible correct answers
            # relevant += len(all_gold_answers)

            # For recall: count all gold answers

            gold_set = {str(a).strip().lower() for a in all_gold_answers}

            # Extract answer from response that is wrapped in {}
            import re

            answers = re.findall(r"\{([^}]*)\}", response)
            if answers:
                # Split multiple answers by comma and clean them
                response_answers = [
                    ans.strip().lower() for ans in answers[0].split(",")
                ]
                response_set = set(response_answers)
                print(f"Response: {response_set}")
            else:
                response_set = set()
                print(f"Response: {response_set}")

            # For precision: count all predicted answers
            retrieved += len(response_set)
            # Count correct matches (intersection)
            correct += len(gold_set & response_set)
            print(f"Gold: {gold_set}")
            print(f"Response: {response_set}")
            print(f"Correct: {correct}")
            print(f"Retrieved: {retrieved}")
            print(f"Relevant: {relevant}")
            print("=" * 20)

    precision = correct / retrieved if retrieved > 0 else 0.0
    recall = correct / relevant if relevant > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")


if __name__ == "__main__":
    main()
