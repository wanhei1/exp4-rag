#!/usr/bin/env python3
"""
深度分析答案匹配问题 - 为什么成功率是0
"""

import json
import re
from NaiveRAG import NaiveRAG
from llm_client import run_llm


def analyze_answer_matching():
    """深度分析答案匹配问题"""
    print("🔍 深度分析答案匹配问题")

    # 使用标准索引
    rag = NaiveRAG(
        embedding_dim=1024, work_dir="./simple_batch_index_256_64", model="bge-large"
    )

    api_key = "sk-87cccfb00dac4bf1a790cc438d43885d"

    # 分析前5个问题
    with open("musique_dev.jsonl", "r", encoding="utf-8") as f:
        for i in range(5):
            line = f.readline()
            if not line:
                break

            data = json.loads(line)
            question = data["question"]
            gold_answer = data["answer"]
            answer_aliases = data.get("answer_aliases", [])
            answerable = data.get("answerable", True)

            print(f"\n{'=' * 50}")
            print(f"问题 {i + 1}: {question[:80]}...")
            print(f"标准答案: {gold_answer}")
            print(f"答案别名: {answer_aliases}")
            print(f"可回答: {answerable}")

            if not answerable:
                print("⏭️ 跳过不可回答的问题")
                continue

            # 生成提示
            prompt = rag.generate_prompt_with_reranking(question, 10)

            # 显示提示的一部分
            print(f"\n📝 提示预览:")
            print(f"{prompt[:300]}...")
            print(f"提示总长度: {len(prompt)} 字符")

            # 调用LLM
            try:
                response = run_llm(
                    prompt=prompt,
                    temperature=0.0,
                    max_tokens=512,
                    openai_api_keys=api_key,
                )

                print(f"\n🤖 LLM完整响应:")
                print(f"'{response}'")
                print(f"响应长度: {len(response)} 字符")

                # 分析答案提取
                print(f"\n🔍 答案提取分析:")

                # 方法1: 大括号提取
                bracket_answers = re.findall(r"\{([^}]*)\}", response)
                print(f"大括号提取: {bracket_answers}")

                # 方法2: 检查是否包含标准答案
                response_lower = response.lower()
                gold_lower = str(gold_answer).lower()

                print(f"标准答案(小写): '{gold_lower}'")
                print(f"响应中是否包含标准答案: {gold_lower in response_lower}")

                # 方法3: 检查别名
                for alias in answer_aliases:
                    alias_lower = str(alias).lower()
                    print(
                        f"别名 '{alias_lower}' 是否在响应中: {alias_lower in response_lower}"
                    )

                # 方法4: 分析为什么LLM说"无法确定"
                if (
                    "无法" in response
                    or "不知道" in response
                    or "cannot" in response.lower()
                ):
                    print("🤔 LLM表示无法回答，分析原因:")

                    # 检查检索到的文档是否真的不相关
                    if "文档中没有" in response or "提供的文档" in response:
                        print("  ❌ LLM认为检索到的文档不相关")

                        # 让我们看看实际检索到了什么
                        query_emb = rag.embedding_model.encode([question])[0]
                        retrieved_texts = rag.vector_store.similarity_search(
                            query_emb, top_k=3
                        )

                        print("  实际检索到的文档:")
                        for j, text in enumerate(retrieved_texts):
                            print(f"    文档{j + 1}: {text[:150]}...")

                            # 检查是否包含答案相关的词
                            text_lower = text.lower()
                            gold_words = gold_lower.split()
                            matches = [
                                word
                                for word in gold_words
                                if len(word) > 2 and word in text_lower
                            ]
                            if matches:
                                print(f"      ✅ 包含答案相关词: {matches}")
                            else:
                                print(f"      ❌ 不包含答案相关词")

                print(f"\n" + "=" * 30)

            except Exception as e:
                print(f"❌ LLM调用失败: {e}")


def test_simple_qa():
    """测试一个简单的已知答案问题"""
    print("\n🧪 测试简单QA")

    # 手动创建一个简单的测试
    simple_context = """
    Arna Selznick is a Canadian director and artist, known for directing Nelvana's 1985 animated film "The Care Bears Movie". Arna owns and operates a studio called Dancingmonkeys with her husband/partner John van Bruggen.
    
    The Toronto Coach Terminal is the central bus station for inter-city services in Toronto, Ontario, Canada. It is located at 610 Bay Street, in the city's Downtown. The terminal is owned by Toronto Coach Terminal Inc., a wholly owned subsidiary of the Toronto Transit Commission (TTC). Greyhound Canada operates services from this terminal.
    """

    simple_question = "Where do Greyhound buses leave from in Toronto?"
    expected_answer = "Toronto Coach Terminal"

    # 构造提示
    from NaiveRAG import naive_prompt

    simple_prompt = naive_prompt + f"Q:{simple_question}\ntexts:{simple_context}\nA:"

    print(f"简单问题: {simple_question}")
    print(f"期望答案: {expected_answer}")

    api_key = "sk-87cccfb00dac4bf1a790cc438d43885d"

    try:
        response = run_llm(
            prompt=simple_prompt,
            temperature=0.0,
            max_tokens=512,
            openai_api_keys=api_key,
        )

        print(f"LLM响应: {response}")

        # 检查答案
        if "toronto coach terminal" in response.lower():
            print("✅ LLM能正确回答简单问题")
        else:
            print("❌ LLM无法正确回答简单问题")

        # 检查格式
        bracket_answers = re.findall(r"\{([^}]*)\}", response)
        if bracket_answers:
            print(f"✅ 找到大括号格式答案: {bracket_answers}")
            if expected_answer.lower() in bracket_answers[0].lower():
                print("✅ 答案匹配成功")
            else:
                print("❌ 答案不匹配")
        else:
            print("❌ 没有找到大括号格式的答案")

    except Exception as e:
        print(f"❌ 测试失败: {e}")


if __name__ == "__main__":
    analyze_answer_matching()
    test_simple_qa()
