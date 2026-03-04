"""
Entry point for the EUREKA reward-design demo.

Prerequisites:
  pip install -r requirements.txt
  export GROQ_API_KEY=...     # from console.groq.com

Usage:
  python run.py                         # defaults: 3 iters, 3 candidates, 40k steps
  python run.py --iterations 5 --candidates 5 --timesteps 80000
"""

import argparse
from eureka import EUREKA


def parse_args():
    p = argparse.ArgumentParser(description="EUREKA reward design demo")
    p.add_argument("--iterations", type=int, default=3, help="Number of LLM/RL rounds")
    p.add_argument("--candidates", type=int, default=3, help="Reward candidates per round")
    p.add_argument(
        "--timesteps",
        type=int,
        default=40_000,
        help="PPO training steps per candidate",
    )
    p.add_argument(
        "--model",
        type=str,
        default="llama-3.3-70b-versatile",
        help="Groq model for reward generation (e.g. llama-3.3-70b-versatile, llama3-8b-8192)",
    )
    p.add_argument("--output", type=str, default="results", help="Directory for results JSON")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    eureka = EUREKA(
        n_iterations=args.iterations,
        n_candidates=args.candidates,
        train_timesteps=args.timesteps,
        output_dir=args.output,
        model=args.model,
    )
    eureka.run()
