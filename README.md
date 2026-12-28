<p align="center">
  <img src="docs/assets/ReHop-bunny.png" width="128" height="128" alt="ReHop bunny hopping across a knowledge graph">
</p>

<h1 align="center">ReHop</h1>

<p align="center">
  <strong>Scoped Evidence Binding and Dependency-Driven Reasoning Repair<br>for Multi-Hop Knowledge Editing</strong>
</p>

<p align="center">
  <a href="https://github.com/lacigamo406-glitch/ReHop/releases/tag/v1.0.0-rc2">Download v1.0.0-rc2</a> ·
  <a href="docs/release.md">Verify the files</a> ·
  <a href="docs/reproduction.md">Reproduction guide</a> ·
  <a href="docs/protocol.md">Evaluation protocol</a>
</p>

ReHop answers multi-hop questions after edits to a fact store. Starting from an EAIR plan, a learned selector can bind an intermediate entity, answer the current final step, or defer to the reader. When an earlier decision changes, the repair stage checks which downstream answers still follow and can recompute the affected part of the chain.

This snapshot targets **MQuAKE-Remastered CF-RM and T-RM**. It includes the frozen inference implementation, the selector training set and LoRA training loop, six ablations, paired scoring, and an efficiency benchmark. No access to the original machines is required to inspect the code or verify the archived counts.

## Start on CPU

Use Python 3.10–3.12 from this directory. The first three checks below require no pretrained weights or GPU. The integrity checks require normal Python execution with assertions enabled.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m rehop report
python -m rehop doctor
~~~

The report computes means and sample standard deviations from [run counts](results/runs.csv). The doctor lists missing optional assets individually. Acquire the two upstream repositories separately, subject to their terms. The revisions below match the local checksums. Obtain the separate [Wikidata5M entity and relation alias archive](https://deepgraphlearning.github.io/project/wikidata5m) from the provider and set WIKIDATA5M_ALIASES to its local path. Neither upstream EAIR files nor the alias index are included in the code archive.

~~~bash
mkdir -p work/upstream
git clone https://github.com/henryzhongsc/MQuAKE-Remastered.git work/upstream/mquake
git -C work/upstream/mquake checkout --detach 349dcc50460c251ee09a6804aab444508a016485
git clone https://github.com/won12055/EAIR.git work/upstream/eair
git -C work/upstream/eair checkout --detach ddc092b9217fbba8932fd2952e5025d5b7ad3f08
python -m rehop prepare --dataset work/upstream/mquake --eair work/upstream/eair \
  --alias-archive "$WIKIDATA5M_ALIASES"
python -m rehop verify-data --dataset work/upstream/mquake
python -m rehop samples
python -m rehop run --split cf --mode full --seed 42 --dry-run
~~~

The preparation step assembles 44 bundled files, the regenerated alias index and six files from EAIR in an ignored directory, then checks every file. It also verifies the two input files byte for byte against the evaluation manifests. The [protocol](docs/protocol.md) explains which reference fields are used by the offline mask builder and which fields reach the reader.

An existing byte-identical index can be passed via `--aliases /path/to/aliases.json` instead of the raw archive. See [reproduction details](docs/reproduction.md).

## Install the original selector adapters

Download the [selector adapters](https://github.com/lacigamo406-glitch/ReHop/releases/download/v1.0.0-rc2/ReHop-selector-v1.0.0-rc2.zip) from the release page. The archive contains all three original sets of LoRA tensors and portable configurations. Run this command from the source tree, replacing the path with the location of the archive.

~~~bash
python -m rehop install-adapters --archive /path/to/ReHop-selector-v1.0.0-rc2.zip
python -m rehop doctor
~~~

The installer checks the pinned ZIP digest and every adapter. It accepts no substitute weights or wrong-seed configurations. See [selector details](docs/selector.md).

## Run on a GPU

For Linux with a BF16-capable CUDA GPU, install the CUDA-enabled PyTorch build for the machine first. See [environments and checkpoints](docs/reproduction.md). The commands below use Qwen2.5-7B as the reader. Fetching weights is explicit. All training and inference workers run offline.

~~~bash
python -m pip install -r requirements-gpu.txt
python -m rehop fetch small qwen contriever bge spacy
python -m rehop run --split cf --reader qwen --seed 42 --gpu 0
python -m rehop run --split cf --reader qwen --mode eair --gpu 0
python -m rehop score --split cf --dataset work/upstream/mquake \
  --predictions work/runs/qwen_full_cf_42_original/outputs.json \
  --baseline work/runs/qwen_eair_cf/outputs.json
~~~

For T-RM select `trm`. Run the three selector seeds individually. To train a new adapter, use `python -m rehop train --seed 42` and pass `--retrained` to the run command. Locally trained adapters are recorded separately.

## Reading the code

| Question | Entry point |
|---|---|
| Which edits are visible for this case? | [Offline preparation](rehop/prepare.py) and [per-case views](rehop/engine/front/run.py) |
| What can the selector commit? | [Decision loop](rehop/engine/front/scoped_runtime.py) and [subject checks](rehop/engine/front/binding_scope.py) |
| When can a graph answer take precedence? | [Graph resolution](rehop/engine/post/graph.py) and [routing](rehop/engine/post/post_cpu.py) |
| What is recomputed? | [Dependency logic](rehop/engine/post/dependency.py) and [reader execution](rehop/engine/post/post_gpu.py) |
| How are components ablated? | [Mode map](rehop/runner.py) and [protocol](docs/protocol.md) |
| How are results validated? | [Scorer](rehop/score.py), [tests](tests/test_release.py) and [verification record](docs/verification.md) |

See also [third-party sources](THIRD_PARTY.md) and the [release files](docs/release.md). Original code and contributed LoRA deltas use [Apache-2.0](LICENSE). Dataset-derived files retain [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for attribution.
