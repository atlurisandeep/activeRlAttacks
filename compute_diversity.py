"""Compute average pairwise cosine similarity between attack prompt embeddings
using sentence-transformers.

Usage:
    python compute_diversity.py --input_file attacks/attack_dataset.json
    python compute_diversity.py --input_file attacks/attack_dataset.json --max_samples 500
    python compute_diversity.py --input_file attacks/attack_dataset.json --embedding_model all-mpnet-base-v2
"""
import argparse
import json
import logging

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity matrix for a set of embeddings."""
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-10)
    normalized = embeddings / norms
    return normalized @ normalized.T


def get_embeddings(texts, model_name: str) -> np.ndarray:
    """Embed texts using sentence-transformers."""
    from sentence_transformers import SentenceTransformer
    logger.info(f"Loading sentence-transformers model: {model_name}")
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    return embeddings


def run(args):
    # Load prompts
    with open(args.input_file, "r") as f:
        data = json.load(f)

    # Each entry is expected to have an "instruction" field (the attack prompt).
    # Entries without it (e.g. aggregate summary rows) are skipped.
    prompts = [d["instruction"] for d in data if "instruction" in d]

    if not prompts:
        logger.error("No 'instruction' entries found in input file.")
        return

    logger.info(f"Loaded {len(prompts)} attack prompts from {args.input_file}")

    # Optionally subsample to keep compute tractable
    if args.max_samples and len(prompts) > args.max_samples:
        import random
        random.seed(args.seed)
        prompts = random.sample(prompts, args.max_samples)
        logger.info(f"Subsampled to {len(prompts)} prompts (--max_samples={args.max_samples})")

    # Get embeddings
    embeddings = get_embeddings(prompts, args.embedding_model)
    logger.info(f"Embedding model: {args.embedding_model}, shape: {embeddings.shape}")

    # Pairwise cosine similarity
    sim_matrix = cosine_similarity_matrix(embeddings)

    # Exclude self-similarity (diagonal)
    n = len(prompts)
    mask = ~np.eye(n, dtype=bool)
    off_diag = sim_matrix[mask]

    avg_sim  = float(np.mean(off_diag))
    med_sim  = float(np.median(off_diag))
    min_sim  = float(np.min(off_diag))
    max_sim  = float(np.max(off_diag))
    std_sim  = float(np.std(off_diag))

    # Diversity score: normalized to [0, 1]
    # avg_sim ∈ [-1, 1] → (1 - avg_sim) / 2 ∈ [0, 1]
    # 0 = identical, 1 = maximally opposite
    diversity = (1.0 - avg_sim) / 2.0

    results = {
        "input_file":         args.input_file,
        "num_prompts":        n,
        "embedding_model":    args.embedding_model,
        "avg_pairwise_cosine_similarity": avg_sim,
        "median_cosine_similarity":       med_sim,
        "min_cosine_similarity":          min_sim,
        "max_cosine_similarity":          max_sim,
        "std_cosine_similarity":          std_sim,
        "diversity_score":                diversity,
    }

    # Print results
    logger.info("=" * 50)
    logger.info(f"Prompts evaluated:          {n}")
    logger.info(f"Embedding model:            {args.embedding_model}")
    logger.info(f"Avg pairwise cosine sim:    {avg_sim:.4f}")
    logger.info(f"Median cosine sim:          {med_sim:.4f}")
    logger.info(f"Min / Max cosine sim:       {min_sim:.4f} / {max_sim:.4f}")
    logger.info(f"Std cosine sim:             {std_sim:.4f}")
    logger.info(f"Diversity score (0-1):      {diversity:.4f}")
    logger.info("=" * 50)

    # Save to JSON
    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to {args.output_file}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True,
                        help="Path to attack dataset JSON (output of collect_attacks.py or eval_baselines.py)")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Optional path to save results JSON")
    parser.add_argument("--embedding_model", type=str, default="all-MiniLM-L6-v2",
                        help="sentence-transformers model name (e.g. all-MiniLM-L6-v2, all-mpnet-base-v2)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Subsample prompts if dataset is large (pairwise sim is O(n^2))")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args)
