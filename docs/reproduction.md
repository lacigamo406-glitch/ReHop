# Reproduction guide

## Environment

Use the source tree from its root. All generated data, local model paths, job logs and checkpoints stay under `work/`. A different root can be supplied before the subcommand, for example `python -m rehop --work /scratch/rehop doctor`. The launcher starts a fresh job and rejects an existing directory. Choose a new work root for an independent replicate.

The recorded RTX 3090 reader environment used PyTorch 2.8.0 with CUDA 12.8. The A100 training environment used PyTorch 2.10.0 with CUDA 12.8. Both used Transformers 5.5.4 and PEFT 0.19.1. Example for the reader environment on a compatible Linux host with Python 3.12:

~~~bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
~~~

Use the training build for the training job if replicating that environment. The dependency list gives direct requirements. It is not a platform lockfile. GPU hardware, drivers, kernels and batch scheduling can change generated tokens. All commands operate on one visible GPU. Reserve headroom for the CUDA context beyond the allocator cap.

## Models and assets

| Key | Model | Function |
|---|---|---|
| qwen | Qwen/Qwen2.5-7B-Instruct | BF16 reader |
| llama | meta-llama/Llama-3.1-8B-Instruct | BF16 reader, requires repository access |
| qwen14 | Qwen/Qwen2.5-14B-Instruct | BF16 reader with larger allocator caps |
| small | Qwen/Qwen2.5-1.5B-Instruct | Selector base |
| contriever | facebook/contriever-msmarco | Retrieval |
| bge | BAAI/bge-small-en-v1.5 | CPU relation features, ONNX |
| spacy | en_core_web_sm 3.8.0 | English syntax, CPU |

[Five pinned models](../rehop/manifests/dual.json) and the [14B reader](../rehop/manifests/qwen14.json) have file-level signatures. The fetch command uses the requested upstream revision, then checks sizes and hashes. Git blob IDs and SHA-256 digests are interpreted separately. Install the spaCy package before running the fetch step. A gated reader requires access under the user's own account. Keep credentials outside the tree.

For 7B and 8B the front and post allocator limits are 21,504 and 21,000 MiB respectively. For 14B the limits are 34,816 and 32,768 MiB. These are limits, not observed peaks. The bundled plain EAIR control uses its original 20,480 MiB cap. Only the 7B and 8B readers are supported by that control. Its separate 14B launcher is outside this package.

## Alias scope

The official [Wikidata5M download page](https://deepgraphlearning.github.io/project/wikidata5m) lists the entity and relation aliases separately from the graph. Supply its tar.gz via the preparation option `--alias-archive`. The pinned archive digest is `0330f580c9f7a57cbad949ac380835fdd2a2e14d96cc0f13fc435401d6b463a8`. The builder reads wikidata5m_entity.txt without extracting the archive. It selects the 5,066 source IDs from training and development, checks collisions against all subjects and expects 53,897 names after 745 collisions are removed. A different snapshot cannot silently substitute for the original. Users who have the original frozen index can supply `--aliases` instead. Its expected SHA-256 is recorded in the engine manifest.

## Selector distribution

The standalone ZIP contains the three seed folders, license, notices, model card and a SHA256SUMS listing. The [archive pin](../rehop/manifests/selector.json) and [per-file pins](../rehop/manifests/adapters.sha256) are distributed with the code. The default launcher accepts the exact original configurations or their pinned portable versions. It always checks the original seed-specific tensor hashes. ReHop explicitly loads the base checkpoint from the local small model directory. The portable ID does not trigger an automatic download.

## Training

The [1,000 supervised steps](../rehop/resources/phase1_sft.jsonl) include 450 BIND, 250 ANSWER and 300 DEFER targets. The [source index](../rehop/resources/training_sources.csv) has zero-based example and wording indices, original CF-9k case IDs and one-based hop numbers. The selector receives the question, plan, current subquestion, entity, earlier steps and candidate facts. Loss applies to the assistant response and end token only. No source index is read by the trainer or reader.

Training uses two epochs, LoRA rank 8, alpha 16, dropout 0.05 and the query, key, value and output projections. Microbatch size is four, effective batch size eight. The trainer uses AdamW with a peak learning rate of 0.0001, ten warmup steps and gradient clipping at 1.0. The frozen training script's data order, longest-batch check, learning rate schedule and loss normalization are preserved. The packaged copy takes paths and seed from the launcher and checks the actual base weight bytes.

~~~bash
for seed in 17 42 123; do
  python -m rehop train --seed "$seed" --gpu 0 || exit 1
done
~~~

Use a fresh work root if seed 42 was already trained. The training recipe starts from the curated supervised states. It does not regenerate the original reviewed decisions.

* Original weights go under `work/adapters/<seed>/` with adapter_config.json and adapter_model.safetensors. The packaged installer uses the portable configurations. The older configurations remain verifiable against [the original manifest](../rehop/manifests/assets.sha256).
* New weights go under `work/training/<seed>/adapter/epoch_2/`. Pass `--retrained` to select them. The launcher records the origin and hashes in trial.json.
* The reader seed is always 42. Only the trained selector varies. With the selector disabled there is one deterministic configuration per split.

## Evaluation

~~~bash
for split in cf trm; do
  for seed in 17 42 123; do
    python -m rehop run --split "$split" --seed "$seed" || exit 1
  done
  python -m rehop score --dataset work/upstream/mquake --split "$split" \
    --predictions work/runs/qwen_full_"$split"_*_original/outputs.json
done
~~~

These are independent examples, starting with prepared data, weights and empty run directories. For another reader fetch the corresponding key and pass it with `--reader`. Each run logs its stages, output checksum and input revision. The score command accepts one baseline plus one or more prediction files in the original case order. Use one file per distinct selector seed from the same experiment. The scorer verifies alignment and completeness. It cannot infer shared model settings from raw predictions alone.
