# Verification record

Local CPU checks for the v1.0 release candidate. These checks separate replay of existing records from new model inference.

| Check | Evidence |
|---|---|
| Engine | The 44 bundled files, separately supplied frozen alias index and six EAIR files match all 51 entries in the original [source manifest](../rehop/manifests/sources.sha256). |
| Input preparation | Both split files matched the original SHA-256 digests. The frozen front loaded both, and its per-case view excluded the designated rows on every case with a mask. |
| Training | All 1,000 records matched the original training file hash, the inference system message, action constraints and the corresponding CF-9k source wording. No exact question strings matched CF-3k or T. This comparison does not rule out shared entities, paraphrases or templates. |
| CPU routing | Using the original 300-case development trace, the 900 full routing records reproduced byte for byte. The no_graph and no_suffix route builders also processed all 900 wordings each. The latter preserved all 25 graph-owned wordings. These are route counts, not answer improvements. |
| Scoring | The new scorer read 42 archived prediction files, checked their completion hashes and re-scored 306,432 wording records across runs. Every SCA and LCA count matched its archive. |
| Other counts | Ten additional rows were checked by recomputing percentages from counts. Their original predictions were unavailable locally. |
| Efficiency | Recreated both 90-wording samples and verified their SHA-256 digests against selection metadata and all 14 profiles. |

[Run records](../results/runs.csv) distinguish **rescored** from **counts_only**. The 42 rescored runs comprise the Qwen-7B full method and six removals (34) and Llama-8B ReHop and EAIR (8). The ten other runs comprise Qwen-7B EAIR (2) and Qwen-14B ReHop and EAIR (8). These files do not contain question-level test predictions or traces.

The development routing digest was a8f2204917137f2815553239fa8c216f980164cae532a526f8586b9f85af33b3. The local check used Python 3.10, NumPy 1.26.4, spaCy 3.8.14, en_core_web_sm 3.8.0 and ONNX Runtime 1.23.2. That archived development trace is not part of this repository.

Neither GPU training nor end-to-end CUDA inference was rerun during packaging. The CPU checks do not establish identical GPU generations. The original development alias index was checked against the engine digest. The full raw Wikidata5M archive was not reprocessed during this packaging pass.


## Selector release integrity

The six original adapter files for seeds 17, 42 and 123 were checked against the original manifest. For each seed, all 224 FP32 tensors retained their original bytes, names and shapes. Each adapter config changed only its base checkpoint path. Archive installation checks all tensor names, dimensions, offsets and finite values, along with the original tensor hashes. No optimizer states, absolute training paths, base model weights or training examples are included in the selector archive.
