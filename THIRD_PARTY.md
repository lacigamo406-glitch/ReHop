# License and attribution map

The [Apache License 2.0](LICENSE) applies to original ReHop software, documentation and the contributed selector LoRA deltas. The scope of this license excludes third-party resources and dataset-derived content. See [NOTICE](NOTICE). The following resources retain their own terms.

## Included in the source distribution

**MQuAKE-Remastered** by Shaochen Zhong et al. [Paper](https://openreview.net/forum?id=m9wG6ai2Xk) · [repository revision](https://github.com/henryzhongsc/MQuAKE-Remastered/tree/349dcc50460c251ee09a6804aab444508a016485) · [upstream license](https://github.com/henryzhongsc/MQuAKE-Remastered/blob/349dcc50460c251ee09a6804aab444508a016485/LICENSE) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The original license notice accompanies the source under third_party/MQuAKE-Remastered-LICENSE. We retain CC BY 4.0 for the transformed data. The contents of rehop/resources/ comprise selected questions and fact statements reformatted into decision states with labeled actions, a source-row map, and a sorted subject ID list. Relation descriptions, their numerical features and aggregate statistics under rehop/engine/front/ include derived benchmark material. The evaluation selection manifests retain case IDs. Full original datasets and per-question evaluation outputs are excluded. The upstream authors have not endorsed this project.

## Included in the selector distribution

The separate adapter package contains the ReHop team's learned LoRA deltas and configurations for [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) from the Qwen Team. The base checkpoint's [Apache-2.0 license](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/LICENSE) and the ReHop adapter license use the same terms. The base weights are excluded. Changes to the base model consist of low-rank attention updates trained on the decision examples described above. The packaged configurations replace the private training path with the public base identifier. See the adapter README, NOTICE and SHA256SUMS in that package.

## Obtained separately

* [EAIR](https://github.com/won12055/EAIR/tree/ddc092b9217fbba8932fd2952e5025d5b7ad3f08) supplies entity parsing, decomposition utilities and prompt files. We found no explicit redistribution license in this pinned checkout. ReHop ships its own interface and checksums. No upstream source or prompts are bundled. Users must arrange access and use the external files under applicable terms.
* [Wikidata5M](https://deepgraphlearning.github.io/project/wikidata5m) by Xiaozhi Wang et al., *KEPLER: A Unified Model for Knowledge Embedding and Pre-trained Language Representation*. The alias archive and filtered table are excluded. The local builder reads the entity aliases twice, scopes them to 5,066 benchmark subjects and discards ambiguous names. Its output must match the original SHA-256. See the [Wikidata structured data terms](https://www.wikidata.org/wiki/Wikidata:Licensing) for the underlying data. We do not apply those terms to the entire third-party archive.
* Model IDs and revisions are pinned in rehop/manifests/dual.json and qwen14.json. The Qwen reader checkpoints, Meta Llama 3.1, Contriever, BGE, spaCy model, and Python libraries must be obtained separately under their respective access conditions. A gated reader requires an authorized account. Neither package contains those weights or dependencies.

The model archive and code archive are separate. Paths in this document refer to the source tree unless noted otherwise.
