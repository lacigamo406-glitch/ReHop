---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
license: apache-2.0
datasets:
- henryzhongsc/MQuAKE-Remastered
language:
- en
tags:
- lora
- knowledge-editing
---

# ReHop evidence selector

These are the three epoch-2 LoRA adapters used by the original ReHop runs. Each adapter is a separate seed. Do not merge or ensemble the three adapters for the reported protocol.

* Base checkpoint [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) from the Qwen Team, Apache-2.0. The base weights must be obtained separately.
* Seeds 17, 42 and 123. Each folder contains 224 FP32 LoRA tensors, covering the query, key, value and output projections in all 28 layers. The deltas have rank 8 and alpha 16.
* Training used 1,000 annotated step states derived from 780 MQuAKE-Remastered CF-9k cases. Targets include 450 BIND, 250 ANSWER and 300 DEFER decisions. The selector is designed for English ReHop candidate lists. DEFER delegates a step to the reader. A selected fact can still be wrong.
* The release edits only the configuration field base_model_name_or_path. It replaces the training host's directory with the public base repository ID. The tensor bytes match the original experiment hashes. See SHA256SUMS and the release manifest in the ReHop source distribution.
* Install with the ReHop command below. The installer validates all files before writing the three seed directories. No raw training data, reader model or base weights are included.

~~~bash
python -m rehop install-adapters --archive /path/to/ReHop-selector-v1.0.0-rc2.zip
python -m rehop doctor
python -m rehop run --reader qwen --split cf --seed 42
~~~

Use the preparation steps in the source README before running inference. The installation command needs only the CPU dependencies. The adapter license covers the contributed deltas. See LICENSE, NOTICE and THIRD_PARTY.md for attribution and the terms of external resources.
