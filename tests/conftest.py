import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import pytest
from adaptive_rag.mock_env import build_world, MockRetriever, MockLLM
from adaptive_rag.pipeline import PipelineConfig


@pytest.fixture(scope="session")
def world():
    passages, qas = build_world(n_questions=240, n_filler=500, seed=1)
    return MockRetriever(passages), MockLLM(), qas


@pytest.fixture
def base_cfg():
    return PipelineConfig(lam=0.5)
