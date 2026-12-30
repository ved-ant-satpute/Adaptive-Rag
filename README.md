# Is Adaptive RAG Really Adapting? A Cost-Accounted Audit of Computation Routing

Code and per-question results for a study of whether routing each question to a cheaper or deeper
RAG pipeline improves on fixed pipelines, once routing signals are charged.

## Main findings (in this setup)
| Check | Gain over the best fixed tier per dataset? |
|---|---|
| Qwen 3B, dense, four datasets (2,400 questions) | None of 105 comparisons |
| Qwen 3B, hybrid, pre-specified test on 1,500 new questions | Not confirmed (-0.004, 95% CI -0.022 to +0.014) |
| Simple threshold rules | No significant gain |
| Qwen 7B, dense and hybrid | No router gain |

The released C-3PO-0.5B proxy, transferred to this setting, reached F1 0.652 against 0.648 for the
multi-step tier, at a higher cost in the full cost formula. This is **not** a reproduction of the C-3PO paper.

## Layout
- `adaptive_rag/`, `scripts/`, `tests/`: implementation
- `notebooks/`: Kaggle (GPU T4) notebooks used for the runs
- `results/`: summaries and per-question results

## Run
```bash
pip install -r requirements.txt
python -m pytest tests
python scripts/run_paper.py --backend mock --quick --out /tmp/demo     # no GPU needed
```
`scripts/run_c3po.py` needs a clone of https://github.com/Chen-GX/C-3PO and the released checkpoint
(`Decaderan/C-3PO-0.5B` on ModelScope). Neither is redistributed here.

Notebooks expect this code to be attached as a Kaggle Dataset, and some need the output of an earlier
run; the first cell of each says what to attach. Cost includes measured latency, so exact values depend on hardware.

## Data
HotpotQA, 2WikiMultihopQA, MuSiQue and SQuAD are downloaded from their public sources. Result files contain
questions and gold answers from these datasets, which remain under their own licences.

## Use of AI assistance
Claude (Anthropic) was used to assist with study design suggestions, code, analysis and drafting.
