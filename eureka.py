"""
EUREKA: Human-Level Reward Design via Coding Large Language Models
Minimal reproduction — Ma et al., 2023  (https://eureka-research.github.io)

Algorithm (one outer loop iteration):
  1. LLM reads environment source code and generates K reward functions
  2. Each candidate is evaluated by training a PPO agent
  3. Training statistics are fed back to the LLM (reward reflection)
  4. LLM generates K improved candidates
  5. Repeat for N iterations; track the best reward function found overall

Key design choices in this reproduction:
  - Environment:  custom 2D PointMass navigation with sparse default reward
  - LLM:          Claude via Anthropic API
  - RL algorithm: PPO (stable-baselines3)
  - Fitness:      success rate on the TRUE task (sparse env), not the shaped reward
"""

import json
import time
from pathlib import Path

from llm_client import LLMClient
from rl_trainer import train_and_evaluate


class EUREKA:
    """
    Runs the EUREKA reward-design loop.

    Args:
        n_iterations:   number of LLM generation + RL evaluation rounds
        n_candidates:   number of reward functions generated per round
        train_timesteps: PPO training budget per candidate
        output_dir:     directory to save results JSON
        model:          Anthropic model to use for reward generation
    """

    def __init__(
        self,
        n_iterations: int = 3,
        n_candidates: int = 3,
        train_timesteps: int = 40_000,
        output_dir: str = "results",
        model: str = "llama-3.3-70b-versatile",
    ):
        self.n_iterations = n_iterations
        self.n_candidates = n_candidates
        self.train_timesteps = train_timesteps
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.llm = LLMClient(model=model)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _eval_candidates(self, candidates: list[tuple], iteration: int) -> list[dict]:
        """Train + evaluate every reward candidate; return result records."""
        results = []
        for idx, (reward_fn, code) in enumerate(candidates):
            print(f"  [Candidate {idx + 1}/{len(candidates)}] Training PPO...")
            t0 = time.time()
            stats = train_and_evaluate(
                reward_fn=reward_fn,
                total_timesteps=self.train_timesteps,
                seed=iteration * 100 + idx,
            )
            elapsed = time.time() - t0
            print(
                f"  [Candidate {idx + 1}] "
                f"success={stats['success_rate']:.1%}  "
                f"dist={stats['mean_distance']:.3f}  "
                f"steps={stats['mean_steps']:.1f}  "
                f"({elapsed:.0f}s)"
            )
            results.append({"code": code, "stats": stats})
        return results

    @staticmethod
    def _best(results: list[dict]) -> dict:
        return max(results, key=lambda r: r["stats"]["success_rate"])

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Execute the full EUREKA loop and return a results dict."""
        print("=" * 60)
        print("EUREKA: LLM-driven Reward Design")
        print("=" * 60)
        print(
            f"  iterations={self.n_iterations}  "
            f"candidates={self.n_candidates}  "
            f"timesteps={self.train_timesteps:,}"
        )
        print()

        # ---- Baseline: sparse reward, no shaping ----
        print("[Baseline] Evaluating PPO with sparse reward (no shaping)...")
        t0 = time.time()
        baseline = train_and_evaluate(reward_fn=None, total_timesteps=self.train_timesteps, seed=0)
        print(
            f"[Baseline] success={baseline['success_rate']:.1%}  "
            f"dist={baseline['mean_distance']:.3f}  "
            f"({time.time() - t0:.0f}s)"
        )
        print()

        all_iterations: list[list[dict]] = []
        best_overall: dict | None = None
        prev_results: list[dict] | None = None

        for it in range(self.n_iterations):
            print(f"--- Iteration {it + 1}/{self.n_iterations} ---")

            # ---- LLM generates reward candidates ----
            if it == 0:
                candidates = self.llm.generate_initial(self.n_candidates)
            else:
                candidates = self.llm.generate_refined(prev_results, self.n_candidates)

            if not candidates:
                print("  [Warning] No valid candidates returned by LLM; skipping iteration.")
                continue

            # ---- Evaluate each candidate ----
            results = self._eval_candidates(candidates, iteration=it)
            all_iterations.append(results)
            prev_results = results

            # ---- Update global best ----
            iter_best = self._best(results)
            if best_overall is None or (
                iter_best["stats"]["success_rate"] > best_overall["stats"]["success_rate"]
            ):
                best_overall = iter_best

            print(
                f"  [Iteration {it + 1} best] "
                f"success={iter_best['stats']['success_rate']:.1%}  "
                f"dist={iter_best['stats']['mean_distance']:.3f}"
            )
            print()

        # ---- Summary ----
        print("=" * 60)
        print("SUMMARY")
        print("=" * 60)
        print(
            f"Baseline (sparse):  "
            f"success={baseline['success_rate']:.1%}  "
            f"dist={baseline['mean_distance']:.3f}"
        )
        if best_overall:
            delta = best_overall["stats"]["success_rate"] - baseline["success_rate"]
            print(
                f"Best EUREKA reward: "
                f"success={best_overall['stats']['success_rate']:.1%}  "
                f"dist={best_overall['stats']['mean_distance']:.3f}  "
                f"(Δ success {delta:+.1%})"
            )
            print()
            print("Best reward function discovered:")
            print("-" * 40)
            print(best_overall["code"])
            print("-" * 40)

        # ---- Persist results ----
        output = {
            "baseline": baseline,
            "iterations": all_iterations,
            "best_overall": best_overall,
        }
        results_path = self.output_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nFull results saved to: {results_path}")

        return output
