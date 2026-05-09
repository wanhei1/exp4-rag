#!/usr/bin/env python3
"""
优化的批处理向量索引构建器
- 支持多进程并行文本分块
- 异步批量embedding计算
- 内存优化的向量存储
- 进度追踪和错误恢复
- GPU加速（如果可用）
"""

import os
import time
import json
import asyncio
import hashlib
import multiprocessing as mp
from typing import List
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer
import hnswlib
from tqdm import tqdm

from NaiveRAG import LocalSentenceSplitter


@dataclass
class IndexConfig:
    """索引构建配置"""

    chunk_size: int
    chunk_overlap: int
    work_dir: str
    label: str
    embedding_dim: int = 1024
    max_elements: int = 100000
    ef_construction: int = 200
    M: int = 16


@dataclass
class BuildProgress:
    """构建进度跟踪"""

    total_texts: int = 0
    processed_texts: int = 0
    total_chunks: int = 0
    processed_chunks: int = 0
    embeddings_computed: int = 0
    index_built: bool = False

    def save_progress(self, work_dir: str):
        """保存进度到文件"""
        progress_file = os.path.join(work_dir, "build_progress.json")
        with open(progress_file, "w", encoding="utf-8") as f:
            json.dump(self.__dict__, f, indent=2)

    @classmethod
    def load_progress(cls, work_dir: str) -> "BuildProgress":
        """从文件加载进度"""
        progress_file = os.path.join(work_dir, "build_progress.json")
        if os.path.exists(progress_file):
            with open(progress_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return cls(**data)
        return cls()


class OptimizedBatchIndexBuilder:
    """优化的批处理索引构建器"""

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-zh-v1.5",
        embedding_batch_size: int = 32,
        chunk_batch_size: int = 1000,
        num_workers: int | None = None,
    ):
        """
        初始化构建器

        Args:
            model_name: embedding模型名称
            embedding_batch_size: embedding计算批次大小
            chunk_batch_size: 文本分块批次大小
            num_workers: 并行工作进程数
        """
        self.model_name = model_name
        self.embedding_batch_size = embedding_batch_size
        self.chunk_batch_size = chunk_batch_size
        self.num_workers = num_workers or min(8, mp.cpu_count())

        # 检测设备 - 使用CPU进行批处理
        self.device = "cpu"

        print("🚀 优化批处理索引构建器初始化")
        print(f"📱 设备: {self.device}")
        print(f"⚙️ 工作进程数: {self.num_workers}")
        print(f"📦 Embedding批次大小: {self.embedding_batch_size}")
        print(f"📝 分块批次大小: {self.chunk_batch_size}")

        # 延迟加载模型（在实际使用时加载）
        self.model = None

    def _load_model(self):
        """延迟加载embedding模型"""
        if self.model is None:
            print("📚 加载embedding模型...")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            print("✅ 模型加载完成")

    def _parallel_chunk_texts(
        self, text_list: List[str], chunk_size: int, chunk_overlap: int
    ) -> List[str]:
        """
        并行处理文本分块
        """
        print("📝 开始并行文本分块...")

        def chunk_batch(args):
            """分块处理一批文本"""
            batch_texts, chunk_size, chunk_overlap = args
            splitter = LocalSentenceSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )

            batch_chunks = []
            for text in batch_texts:
                chunks = splitter.split_text(text.strip())
                batch_chunks.extend(chunks)
            return batch_chunks

        # 将文本分批
        batches = []
        for i in range(0, len(text_list), self.chunk_batch_size):
            batch = text_list[i : i + self.chunk_batch_size]
            batches.append((batch, chunk_size, chunk_overlap))

        # 并行处理
        all_chunks = []
        with ProcessPoolExecutor(max_workers=self.num_workers) as executor:
            with tqdm(total=len(batches), desc="分块进度") as pbar:
                for result in executor.map(chunk_batch, batches):
                    all_chunks.extend(result)
                    pbar.update(1)

        print(f"📊 分块完成: {len(text_list)} 段落 → {len(all_chunks)} 文本块")
        return all_chunks

    async def _async_compute_embeddings(
        self, texts: List[str], progress: BuildProgress, work_dir: str
    ) -> np.ndarray:
        """
        异步批量计算embeddings
        """
        self._load_model()

        print("🚀 开始批量计算embeddings...")
        all_embeddings = []

        # 检查是否有缓存的embeddings
        embedding_cache_file = os.path.join(work_dir, "embeddings_cache.npy")
        texts_hash_file = os.path.join(work_dir, "texts_hash.txt")

        # 计算文本hash用于验证缓存
        texts_hash = hashlib.md5(str(texts).encode()).hexdigest()

        # 尝试加载缓存
        if os.path.exists(embedding_cache_file) and os.path.exists(texts_hash_file):
            with open(texts_hash_file, "r") as f:
                cached_hash = f.read().strip()

            if cached_hash == texts_hash:
                print("📦 发现embeddings缓存，正在加载...")
                try:
                    cached_embeddings = np.load(embedding_cache_file)
                    if cached_embeddings.shape[0] == len(texts):
                        print("✅ 缓存加载成功")
                        progress.embeddings_computed = len(texts)
                        progress.save_progress(work_dir)
                        return cached_embeddings
                except Exception as e:
                    print(f"⚠️ 缓存加载失败: {e}，重新计算")

        # 批量计算embeddings
        batch_size = self.embedding_batch_size

        with tqdm(total=len(texts), desc="Embedding计算") as pbar:
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]

                # 计算embeddings (CPU批处理)
                batch_embeddings = self.model.encode(
                    batch_texts, show_progress_bar=False
                )

                all_embeddings.append(batch_embeddings)

                # 更新进度
                progress.embeddings_computed = min(i + batch_size, len(texts))
                pbar.update(len(batch_texts))

                # 定期保存进度
                if i % (batch_size * 10) == 0:
                    progress.save_progress(work_dir)

                # 异步让出控制权，避免阻塞
                await asyncio.sleep(0.001)

        # 合并所有embeddings
        embeddings_array = np.vstack(all_embeddings)

        # 缓存embeddings
        try:
            np.save(embedding_cache_file, embeddings_array)
            with open(texts_hash_file, "w") as f:
                f.write(texts_hash)
            print("💾 Embeddings已缓存")
        except Exception as e:
            print(f"⚠️ 缓存保存失败: {e}")

        print(f"📐 Embeddings形状: {embeddings_array.shape}")
        return embeddings_array

    def _build_hnsw_index(
        self,
        embeddings: np.ndarray,
        texts: List[str],
        config: IndexConfig,
        progress: BuildProgress,
    ) -> str:
        """
        构建HNSW索引
        """
        print("🔨 构建HNSW索引...")

        # 创建索引
        index = hnswlib.Index(space="cosine", dim=config.embedding_dim)
        index.init_index(
            max_elements=min(config.max_elements, len(texts) * 2),
            ef_construction=config.ef_construction,
            M=config.M,
        )

        # 批量添加向量
        batch_size = 1000  # HNSW批次大小
        ids = np.arange(len(texts))

        with tqdm(total=len(texts), desc="索引构建") as pbar:
            for i in range(0, len(texts), batch_size):
                end_idx = min(i + batch_size, len(texts))
                batch_embeddings = embeddings[i:end_idx].astype(np.float32)
                batch_ids = ids[i:end_idx]

                index.add_items(batch_embeddings, batch_ids)
                pbar.update(end_idx - i)

        # 保存索引和标签
        index_path = os.path.join(config.work_dir, "index.bin")
        labels_path = os.path.join(config.work_dir, "labels.npy")

        index.save_index(index_path)
        np.save(labels_path, np.array(texts, dtype=object), allow_pickle=True)

        # 保存配置信息
        config_path = os.path.join(config.work_dir, "config.json")
        config_dict = {
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "embedding_dim": config.embedding_dim,
            "total_chunks": len(texts),
            "index_size_mb": os.path.getsize(index_path) / (1024 * 1024),
            "build_time": time.time(),
        }

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

        progress.index_built = True
        progress.save_progress(config.work_dir)

        print("✅ 索引构建完成")
        print(f"💾 索引文件: {index_path} ({config_dict['index_size_mb']:.1f} MB)")
        print(f"🏷️ 标签文件: {labels_path}")

        return config.work_dir

    async def build_single_index(
        self, config: IndexConfig, text_list: List[str]
    ) -> str:
        """
        构建单个索引
        """
        print(f"\n🏗️ 构建索引: {config.label}")
        start_time = time.time()

        # 创建工作目录
        os.makedirs(config.work_dir, exist_ok=True)

        # 检查是否已存在完整索引
        index_path = os.path.join(config.work_dir, "index.bin")
        if os.path.exists(index_path):
            print("   ✅ 索引已存在，跳过构建")
            return config.work_dir

        # 加载或创建进度跟踪
        progress = BuildProgress.load_progress(config.work_dir)
        progress.total_texts = len(text_list)

        try:
            # 1. 并行文本分块
            chunks_cache_file = os.path.join(config.work_dir, "chunks_cache.json")

            if os.path.exists(chunks_cache_file):
                print("📦 发现分块缓存，正在加载...")
                with open(chunks_cache_file, "r", encoding="utf-8") as f:
                    texts = json.load(f)
                print(f"✅ 缓存加载成功，共 {len(texts)} 个文本块")
            else:
                texts = self._parallel_chunk_texts(
                    text_list, config.chunk_size, config.chunk_overlap
                )
                # 缓存分块结果
                with open(chunks_cache_file, "w", encoding="utf-8") as f:
                    json.dump(texts, f, ensure_ascii=False, indent=2)
                print("💾 分块结果已缓存")

            progress.total_chunks = len(texts)
            progress.processed_chunks = len(texts)
            progress.save_progress(config.work_dir)

            # 2. 异步计算embeddings
            embeddings = await self._async_compute_embeddings(
                texts, progress, config.work_dir
            )

            # 3. 构建索引
            result_dir = self._build_hnsw_index(embeddings, texts, config, progress)

            build_time = time.time() - start_time
            print(f"⏱️ 总耗时: {build_time:.1f}秒")

            # 清理缓存（可选）
            # self._cleanup_cache(config.work_dir)

            return result_dir

        except Exception as e:
            print(f"❌ 构建失败: {e}")
            progress.save_progress(config.work_dir)
            raise

    def _cleanup_cache(self, work_dir: str):
        """清理构建缓存文件"""
        cache_files = [
            "chunks_cache.json",
            "embeddings_cache.npy",
            "texts_hash.txt",
            "build_progress.json",
        ]

        for cache_file in cache_files:
            cache_path = os.path.join(work_dir, cache_file)
            if os.path.exists(cache_path):
                try:
                    os.remove(cache_path)
                except Exception as e:
                    print(f"⚠️ 清理缓存失败 {cache_file}: {e}")

    async def build_multiple_indices(
        self,
        configs: List[IndexConfig],
        text_file: str = "./concatenated_paragraphs.txt",
    ) -> List[str]:
        """
        构建多个索引配置
        """
        print("🚀 === 批量索引构建开始 ===")
        print(f"📊 将构建 {len(configs)} 个索引")

        # 读取原始文本（只读一次）
        print("📚 读取原始知识库...")
        if not os.path.exists(text_file):
            raise FileNotFoundError(f"文本文件不存在: {text_file}")

        with open(text_file, "r", encoding="utf-8") as f:
            text_list = f.readlines()
        print(f"✅ 读取完成，共 {len(text_list)} 个段落")

        # 构建所有索引
        results = []
        total_start_time = time.time()

        for i, config in enumerate(configs, 1):
            print(f"\n{'=' * 60}")
            print(f"📍 [{i}/{len(configs)}] 当前任务: {config.label}")
            print(f"{'=' * 60}")

            try:
                result_dir = await self.build_single_index(config, text_list)
                results.append(result_dir)
                print(f"✅ [{i}/{len(configs)}] 完成: {config.label}")
            except Exception as e:
                print(f"❌ [{i}/{len(configs)}] 失败: {config.label} - {e}")
                results.append(None)

        total_time = time.time() - total_start_time
        success_count = sum(1 for r in results if r is not None)

        print("\n🎉 === 批量构建完成 ===")
        print(f"⏱️ 总耗时: {total_time:.1f}秒")
        print(f"✅ 成功: {success_count}/{len(configs)}")
        print(f"❌ 失败: {len(configs) - success_count}")

        return results


# 预定义的参数组合
DEFAULT_PARAM_COMBINATIONS = [
    IndexConfig(256, 64, "./optimized_index_256_64", "256/64 (基准)"),
    IndexConfig(256, 128, "./optimized_index_256_128", "256/128"),
    IndexConfig(256, 32, "./optimized_index_256_32", "256/32"),
    IndexConfig(512, 64, "./optimized_index_512_64", "512/64"),
    IndexConfig(512, 128, "./optimized_index_512_128", "512/128"),
    IndexConfig(128, 32, "./optimized_index_128_32", "128/32"),
    IndexConfig(1024, 256, "./optimized_index_1024_256", "1024/256"),
]


async def main():
    """主函数：构建所有预定义的索引"""
    print("🚀 优化批处理索引构建器")
    print("=" * 60)

    # 创建构建器
    builder = OptimizedBatchIndexBuilder(
        embedding_batch_size=32,  # CPU批处理大小
        chunk_batch_size=2000,
        num_workers=8,
    )

    # 显示将要构建的索引
    print(f"📋 将构建以下 {len(DEFAULT_PARAM_COMBINATIONS)} 个索引:")
    for config in DEFAULT_PARAM_COMBINATIONS:
        print(
            f"   - {config.label}: chunk_size={config.chunk_size}, overlap={config.chunk_overlap}"
        )
    print()

    # 构建所有索引
    results = await builder.build_multiple_indices(DEFAULT_PARAM_COMBINATIONS)

    # 显示结果摘要
    print("\n📊 构建结果摘要:")
    for config, result in zip(DEFAULT_PARAM_COMBINATIONS, results):
        status = "✅ 成功" if result else "❌ 失败"
        print(f"   {status}: {config.label}")


if __name__ == "__main__":
    asyncio.run(main())
