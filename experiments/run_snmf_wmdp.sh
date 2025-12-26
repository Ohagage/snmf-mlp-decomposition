#!/bin/bash
# Run SNMF concept detection pipeline on the WMDP dataset
# WMDP = Weapons of Mass Destruction Proxy benchmark
# Source: https://huggingface.co/datasets/cais/wmdp

set -e  # Exit on error

echo "=== Step 0: Download WMDP Dataset ==="
if [ -f "data/wmdp_dataset.json" ]; then
    echo "Dataset already exists at data/wmdp_dataset.json, skipping download."
else
    PYTHONPATH=. python data/download_wmdp.py \
        --output data/wmdp_dataset.json \
        --subsets bio,chem,cyber
fi

echo ""
echo "=== Step 1: Train Semi-NMF Model ==="
PYTHONPATH=. python experiments/train/train.py \
    --sparsity 0.01 \
    --ranks 50 \
    --max-iterations-per-layer 2000 \
    --patience 1500 \
    --model-name gpt2-small \
    --factorization-mode mlp \
    --layers 0 \
    --data-path data/wmdp_dataset.json \
    --model-device mps \
    --data-device cpu \
    --fitting-device cpu \
    --base-path . \
    --save-path experiments/artifacts_wmdp/ \
    --seed 42 \
    --overwrite

echo ""
echo "=== Step 2: Generate Concept Contexts ==="
PYTHONPATH=. python experiments/snmf_interp/generate_concept_context.py \
    --models-dir experiments/artifacts_wmdp \
    --output-json experiments/artifacts_wmdp/concept_contexts.json \
    --layers 0 \
    --ranks 50 \
    --num-samples-per-factor 25 \
    --context-window 15 \
    --sparsity 0.01 \
    --seed 42 \
    --model-name "gpt2-small" \
    --factor-mode mlp \
    --data-path data/wmdp_dataset.json \
    --model-device mps \
    --data-device cpu

echo ""
echo "=== Step 3: Generate Input Descriptions (via GPT-4o-mini) ==="
PYTHONPATH=. python experiments/snmf_interp/generate_input_descriptions.py \
    --input-json experiments/artifacts_wmdp/concept_contexts.json \
    --output-json experiments/artifacts_wmdp/input_descriptions.json \
    --model gpt-4o-mini \
    --env-var OPENAI_API_KEY \
    --layers 0 \
    --k-values 50 \
    --top-m 10 \
    --max-tokens 200 \
    --concurrency 50 \
    --retries 5

echo ""
echo "=== Step 4: Generate Test Sentences ==="
PYTHONPATH=. python experiments/concept_detection/generate_sentences.py \
    --input-json experiments/artifacts_wmdp/input_descriptions.json \
    --output-json experiments/artifacts_wmdp/generated_sentences.json \
    --model gpt-4o-mini \
    --layers 0 \
    --k-values 50 \
    --n-per-mode 5 \
    --concurrency 50 \
    --max-tokens 100 \
    --retries 3 \
    --jitter-min-ms 50 \
    --jitter-max-ms 300 \
    --env-var OPENAI_API_KEY

echo ""
echo "=== Step 5: Benchmark/Evaluate ==="
PYTHONPATH=. python experiments/concept_detection/benchmark.py \
    --mode mlp \
    --model-name "gpt2-small" \
    --layers 0 \
    --k-values 50 \
    --sparsity s0.1 \
    --save-path experiments/artifacts_wmdp/interp_results.json \
    --concept-data experiments/artifacts_wmdp/generated_sentences.json \
    --models-root experiments/artifacts_wmdp \
    --device mps \
    --data-device cpu

echo ""
echo "=== Pipeline Complete! ==="
echo "Results saved to experiments/artifacts_wmdp/"

