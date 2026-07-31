# REAM

Official implementation of **REAM** (**Reasoning-Head-Aware Merging**), a training-free model-merging framework for compressing reasoning in LLM-based recommender systems.

Slow-thinking recommenders generate structured reasoning traces before predicting a rating. Although these traces can improve recommendation accuracy, they often contain redundant elaboration that increases inference latency and cost. REAM reduces this overhead by merging the concise behaviour of a fast-thinking recommender into a slow-thinking model, without additional training or changes to decoding.

Unlike conventional methods that apply a single merge coefficient across the model, REAM assigns a separate coefficient to each attention head. The allocation is guided by three head-level signals:

1. **Retrieval criticality**, which measures how strongly a head supports the retrieval and propagation of user–item evidence during reasoning.
2. **Decision faithfulness**, which measures how strongly the final rating relies on a head’s connection to the preceding reasoning trace.
3. **Update sensitivity**, estimated using the diagonal empirical Fisher, which captures how risky it is to inject the fast-thinking update into each head.

REAM combines these signals in a constrained allocation objective that maximizes the injection of fast-thinking conciseness while limiting perturbations to reasoning-critical components. The resulting merged model produces shorter reasoning traces while preserving recommendation accuracy.


## Pipeline

```text
build_task_vectors.py
    └── Compute the fast-thinking task vector:
        Δ_F = θ_F − θ_B

01_head_reasoning_aware.py
    └── Estimate retrieval criticality and decision faithfulness (§4.1)

02_head_update_sensitivity.py
    └── Estimate Fisher-weighted update sensitivity (§4.2)
        using the diagonal empirical Fisher and Δ_F²,
        then aggregate the results into paired Q/O and K/V tracks

03_allocation.py
    └── Solve for the head-wise merge coefficients using
        the water-filling allocation procedure (§4.3)

04_merge.py
    └── Apply the optimized coefficients α* and construct
        the merged checkpoint

run.py
    └── End-to-end driver:
        allocate coefficients → merge checkpoints → evaluate
```

`build_task_vectors.py` and `01_head_reasoning_aware.py` can be run
independently and in any order. `02_head_update_sensitivity.py` must run
after `build_task_vectors.py`, since it loads the task vector pickle that
script produces. All three steps must be completed before running `run.py`.

### Full Pipeline for One Domain

The following example runs the complete pipeline for the `book` domain:

```bash
# 1. Build the fast-thinking task vector
python utils/build_task_vectors.py --domain book

# 2. Estimate reasoning-aware head scores
python 01_head_reasoning_aware.py --domain book --gpu 0

# 3. Estimate Fisher-weighted update sensitivity
python 02_head_update_sensitivity.py \
    --domain book \
    --out_dir /path/to/fisher_output_dir

# 4. Allocate coefficients, merge the models, and evaluate
python run.py --domain book --gpu 0 --out_root /path/to/output_root
```