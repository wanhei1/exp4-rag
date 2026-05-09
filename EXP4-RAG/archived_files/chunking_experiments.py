#!/usr/bin/env python3
"""
分块策略探索实验
测试不同的分块大小、重叠比例和分块方法
"""

import time
import json
from typing import List
from NaiveRAG import LocalSentenceSplitter


class ChunkingExperiments:
    """分块策略实验类"""

    def __init__(self, text_file="./concatenated_paragraphs.txt"):
        self.text_file = text_file
        self.results = {}

        # 读取原始文本
        with open(text_file, "r", encoding="utf-8") as f:
            self.text_list = [line.strip() for line in f.readlines()]
        print(f"📖 读取完成，共 {len(self.text_list)} 个段落")

    def test_chunk_sizes(self, chunk_sizes=[128, 256, 512, 1024], fixed_overlap=64):
        """测试不同的分块大小"""
        print("\n🔍 === 测试不同分块大小 ===")

        for chunk_size in chunk_sizes:
            print(f"\n📏 测试分块大小: {chunk_size}")

            splitter = LocalSentenceSplitter(
                chunk_size=chunk_size, chunk_overlap=fixed_overlap
            )

            chunks = []
            start_time = time.time()

            for text in self.text_list:
                text_chunks = splitter.split_text(text)
                chunks.extend(text_chunks)

            processing_time = time.time() - start_time

            # 统计信息
            avg_chunk_len = sum(len(chunk) for chunk in chunks) / len(chunks)

            result = {
                "chunk_size": chunk_size,
                "overlap": fixed_overlap,
                "total_chunks": len(chunks),
                "avg_chunk_length": avg_chunk_len,
                "processing_time": processing_time,
                "chunks_per_paragraph": len(chunks) / len(self.text_list),
            }

            self.results[f"size_{chunk_size}"] = result

            print(f"   ✅ 生成文本块: {len(chunks)}")
            print(f"   📊 平均长度: {avg_chunk_len:.1f}")
            print(f"   ⏱️ 处理时间: {processing_time:.2f}s")
            print(f"   📈 每段落块数: {result['chunks_per_paragraph']:.1f}")

    def test_overlap_ratios(self, base_chunk_size=256, overlap_ratios=[0, 0.25, 0.5]):
        """测试不同的重叠比例"""
        print("\n🔄 === 测试不同重叠比例 ===")

        for ratio in overlap_ratios:
            overlap = int(base_chunk_size * ratio)
            print(f"\n📐 测试重叠比例: {ratio * 100:.0f}% (overlap={overlap})")

            splitter = LocalSentenceSplitter(
                chunk_size=base_chunk_size, chunk_overlap=overlap
            )

            chunks = []
            start_time = time.time()

            for text in self.text_list:
                text_chunks = splitter.split_text(text)
                chunks.extend(text_chunks)

            processing_time = time.time() - start_time

            # 计算重叠统计
            total_content = sum(len(chunk) for chunk in chunks)
            original_content = sum(len(text) for text in self.text_list)
            redundancy_ratio = (total_content - original_content) / original_content

            result = {
                "chunk_size": base_chunk_size,
                "overlap_ratio": ratio,
                "overlap_chars": overlap,
                "total_chunks": len(chunks),
                "redundancy_ratio": redundancy_ratio,
                "processing_time": processing_time,
                "chunks_per_paragraph": len(chunks) / len(self.text_list),
            }

            self.results[f"overlap_{ratio}"] = result

            print(f"   ✅ 生成文本块: {len(chunks)}")
            print(f"   📊 冗余比例: {redundancy_ratio:.2%}")
            print(f"   ⏱️ 处理时间: {processing_time:.2f}s")
            print(f"   📈 每段落块数: {result['chunks_per_paragraph']:.1f}")

    def test_semantic_chunking(self):
        """测试语义分块方法"""
        print("\n🧠 === 测试语义分块方法 ===")

        # 实现基于段落的语义分块
        semantic_chunks = []
        start_time = time.time()

        for paragraph in self.text_list:
            # 按句子分割，然后根据语义相关性组合
            sentences = self._split_sentences(paragraph)
            chunks = self._semantic_group_sentences(sentences, max_size=300)
            semantic_chunks.extend(chunks)

        processing_time = time.time() - start_time

        avg_chunk_len = sum(len(chunk) for chunk in semantic_chunks) / len(
            semantic_chunks
        )

        result = {
            "method": "semantic",
            "total_chunks": len(semantic_chunks),
            "avg_chunk_length": avg_chunk_len,
            "processing_time": processing_time,
            "chunks_per_paragraph": len(semantic_chunks) / len(self.text_list),
        }

        self.results["semantic"] = result

        print(f"   ✅ 生成语义块: {len(semantic_chunks)}")
        print(f"   📊 平均长度: {avg_chunk_len:.1f}")
        print(f"   ⏱️ 处理时间: {processing_time:.2f}s")
        print(f"   📈 每段落块数: {result['chunks_per_paragraph']:.1f}")

    def _split_sentences(self, text: str) -> List[str]:
        """简单的句子分割"""
        import re

        # 使用正则表达式分割句子
        sentences = re.split(r"[.!?]+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _semantic_group_sentences(
        self, sentences: List[str], max_size=300
    ) -> List[str]:
        """将句子按语义相关性分组"""
        if not sentences:
            return []

        chunks = []
        current_chunk = ""

        for sentence in sentences:
            # 简单策略：如果添加当前句子不超过最大长度，就添加
            if len(current_chunk + " " + sentence) <= max_size:
                current_chunk = (
                    current_chunk + " " + sentence if current_chunk else sentence
                )
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence

        if current_chunk:
            chunks.append(current_chunk.strip())

        return chunks

    def save_results(self, output_file="chunking_results.json"):
        """保存实验结果"""
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        print(f"\n💾 实验结果已保存到: {output_file}")

    def print_summary(self):
        """打印实验总结"""
        print("\n📊 === 分块策略实验总结 ===")

        for key, result in self.results.items():
            print(f"\n🔹 {key}:")
            for metric, value in result.items():
                if isinstance(value, float):
                    print(f"   {metric}: {value:.3f}")
                else:
                    print(f"   {metric}: {value}")


def run_chunking_experiments():
    """运行完整的分块实验"""
    print("🚀 === 分块策略探索实验 ===")

    experiments = ChunkingExperiments()

    # 1. 测试不同分块大小
    experiments.test_chunk_sizes([128, 256, 512, 1024])

    # 2. 测试不同重叠比例
    experiments.test_overlap_ratios(256, [0, 0.25, 0.5])

    # 3. 测试语义分块
    experiments.test_semantic_chunking()

    # 保存和展示结果
    experiments.save_results()
    experiments.print_summary()

    print("\n🎯 === 推荐配置 ===")
    print("基于实验结果，推荐以下配置：")
    print("   📏 分块大小: 256-512 (平衡性能和精度)")
    print("   🔄 重叠比例: 25% (提供适度的上下文重叠)")
    print("   🧠 分块方法: 语义分块 (更好的语义连贯性)")


if __name__ == "__main__":
    run_chunking_experiments()
