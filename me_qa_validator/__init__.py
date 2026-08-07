"""Mechanical Engineering QA Validator.

Quality-check generated QA pairs against six criteria:
  1. Premise sufficiency
  2. Visual enforcement
  3. Question reasonableness
  4. Multi-hop requirement
  5. Difficulty requirement
  6. Mechanical relevance
"""

from .cli import main

__all__ = ["main"]
