"""
LLM client for EUREKA reward function generation.

Two prompts mirror the paper's pipeline:
  1. GENERATION  — produce K reward function candidates from environment code
  2. REFLECTION  — given training stats, produce K improved candidates

All generated code is exec'd in a sandboxed namespace and validated before
being returned. Invalid functions are silently dropped.
"""

import re
import os
import time
from pathlib import Path

from openai import OpenAI


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_GENERATION_PROMPT = """\
You are an expert reinforcement learning engineer specializing in reward design.

## Task
Design reward functions for a 2D point mass navigation task.
The agent must learn to move a point mass to a goal position as quickly as possible.

## Environment Source Code
```python
{env_source}
```

## Why This Is Hard
The default reward is SPARSE (+1 only on reaching the goal, 0 otherwise).
With sparse reward, a PPO agent almost never stumbles on the goal and learns nothing.
Your reward functions should be DENSE to guide learning effectively.

## Reward Function Interface
Write Python functions with this exact signature:

```python
def compute_reward(obs, action, info):
    # obs:    np.ndarray shape=(6,)  — [x, y, vx, vy, goal_x, goal_y]
    # action: np.ndarray shape=(2,)  — [ax, ay]
    # info:   dict with keys:
    #           distance      (float)  current L2 distance to goal
    #           prev_distance (float)  distance at previous step
    #           reached       (bool)   True if within goal_threshold
    #           speed         (float)  current speed magnitude
    #           step          (int)    current step count
    # numpy is available as `np`
    ...
    return reward  # scalar float
```

## Ideas to Consider
- Progress shaping:   reward += prev_distance - distance
- Terminal bonus:     reward += large_bonus if reached
- Step penalty:       reward -= small_cost  (encourages speed)
- Velocity alignment: reward proportional to velocity dot product with goal direction
- Braking near goal:  penalise speed when distance is small

## Output Format
Write exactly {n_candidates} different candidates. \
Use separate ```python``` code blocks numbered with comments.

```python
# Candidate 1
def compute_reward(obs, action, info):
    ...
    return reward
```

```python
# Candidate 2
def compute_reward(obs, action, info):
    ...
    return reward
```
"""

_REFLECTION_PROMPT = """\
You are an expert reinforcement learning engineer reviewing reward design results.

## Previous Candidates and Training Results
{results_summary}

## Best Result This Round
- Success rate:   {best_success:.1%}
- Mean distance:  {best_distance:.3f}
- Mean steps:     {best_steps:.1f}

## Diagnosis
{diagnosis}

## Task
Write {n_candidates} IMPROVED reward functions.
Build on what worked, fix what didn't.
Keep the same function signature: def compute_reward(obs, action, info) -> float
numpy is available as `np`.

## Output Format
Exactly {n_candidates} ```python``` code blocks, each with a single \
`compute_reward` function.
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_env_source() -> str:
    path = Path(__file__).parent / "point_mass_env.py"
    return path.read_text()


def _extract_code_blocks(text: str) -> list[str]:
    """Pull all ```python ... ``` blocks from LLM output."""
    pattern = r"```python\s*\n(.*?)```"
    return [m.strip() for m in re.findall(pattern, text, re.DOTALL)]


def _compile(code: str):
    """
    Exec code in a restricted namespace and return (fn, error_str).
    Returns (None, error_msg) on failure.
    """
    namespace = {"np": __import__("numpy")}
    try:
        exec(code, namespace)  # noqa: S102
    except Exception as exc:
        return None, f"exec error: {exc}"
    fn = namespace.get("compute_reward")
    if fn is None:
        return None, "no compute_reward function found"
    return fn, None


def _diagnose(results: list[dict]) -> str:
    best = max(results, key=lambda r: r["stats"]["success_rate"])
    rate = best["stats"]["success_rate"]
    if rate < 0.1:
        return (
            "The agent is barely reaching the goal. "
            "Consider much stronger distance guidance — "
            "e.g. a large negative-distance term or a big terminal bonus."
        )
    if rate < 0.5:
        return (
            "The agent reaches the goal sometimes but inconsistently. "
            "Try tuning the balance between progress shaping and terminal bonus, "
            "and consider adding a step penalty for efficiency."
        )
    return (
        "Good progress! The agent reaches the goal reliably. "
        "Focus on efficiency: reduce mean_steps by adding a step penalty "
        "or a velocity-alignment bonus."
    )


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class LLMClient:
    """Wraps the Groq API for EUREKA reward generation."""

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.client = OpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
        self.model_name = model
        self._env_source = _read_env_source()

    def _call(self, prompt: str, retries: int = 5) -> str:
        """Call Groq with exponential backoff on rate-limit errors."""
        delay = 10
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.choices[0].message.content
            except Exception as e:
                if "429" in str(e) and attempt < retries - 1:
                    print(f"    [LLM] Rate limited, retrying in {delay}s...")
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise

    def _parse_candidates(self, text: str, n: int) -> list[tuple]:
        """Return list of (fn, code_str) for valid compiled functions."""
        blocks = _extract_code_blocks(text)
        candidates = []
        for code in blocks[:n]:
            fn, err = _compile(code)
            if fn is not None:
                candidates.append((fn, code))
            else:
                print(f"    [LLM] Skipping invalid candidate: {err}")
        return candidates

    def generate_initial(self, n_candidates: int = 3) -> list[tuple]:
        """Generate the first round of reward function candidates."""
        prompt = _GENERATION_PROMPT.format(
            env_source=self._env_source,
            n_candidates=n_candidates,
        )
        print(f"    [LLM] Calling {self.model_name} for initial generation...")
        text = self._call(prompt)
        candidates = self._parse_candidates(text, n_candidates)
        print(f"    [LLM] {len(candidates)}/{n_candidates} candidates compiled successfully")
        return candidates

    def generate_refined(self, prev_results: list[dict], n_candidates: int = 3) -> list[tuple]:
        """Generate improved candidates given previous training results."""
        summary_parts = []
        for i, r in enumerate(prev_results):
            s = r["stats"]
            summary_parts.append(
                f"### Candidate {i + 1}\n"
                f"```python\n{r['code']}\n```\n"
                f"success_rate={s['success_rate']:.1%}  "
                f"mean_distance={s['mean_distance']:.3f}  "
                f"mean_steps={s['mean_steps']:.1f}"
            )

        best = max(prev_results, key=lambda r: r["stats"]["success_rate"])
        prompt = _REFLECTION_PROMPT.format(
            results_summary="\n\n".join(summary_parts),
            best_success=best["stats"]["success_rate"],
            best_distance=best["stats"]["mean_distance"],
            best_steps=best["stats"]["mean_steps"],
            diagnosis=_diagnose(prev_results),
            n_candidates=n_candidates,
        )
        print(f"    [LLM] Calling {self.model_name} for reflection + refinement...")
        text = self._call(prompt)
        candidates = self._parse_candidates(text, n_candidates)
        print(f"    [LLM] {len(candidates)}/{n_candidates} candidates compiled successfully")
        return candidates
