"""UNSW-NB15 intrusion detection pipeline.

This package contains all modules for the IDS project:
- config: central configuration (paths, seed, model settings)
- data: loading and validation
- features: preprocessing
- models: the five classifiers
- train: fitting
- metrics: evaluation metrics
- evaluate: scoring
- ensembles: voting and fusion
- tuning: threshold optimisation
- explain: feature importance
- multiclass: 10-family extension
- committee: save/load trained models
- charts: figure generation
- errors: error analysis
- demo: live committee demo
- gui: desktop application
- gui_charts: interactive chart builders
- make_report_figures: script to generate report figures
- pipeline: main orchestrator
"""

from .config import SEED

__all__ = ["SEED"]
