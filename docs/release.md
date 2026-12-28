# ReHop v1.0.0-rc2

## Release files

Download the following three files from the same GitHub release.

| File | Contents |
|---|---|
| `ReHop-source-v1.0.0-rc2.zip` | ReHop code, 1,000 selector training records, tests, aggregate results and reproduction instructions |
| `ReHop-selector-v1.0.0-rc2.zip` | Original LoRA adapters for seeds 17, 42 and 123 |
| `SHA256SUMS` | SHA-256 checksums for the two named ZIP files |

In the download directory, run the following commands. On macOS, use `shasum -a 256 -c SHA256SUMS` for the first step. The checksums cover the named archives. GitHub also generates its own source archives with different packaging.

~~~bash
sha256sum -c SHA256SUMS
unzip ReHop-source-v1.0.0-rc2.zip
cd ReHop
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m rehop install-adapters --archive ../ReHop-selector-v1.0.0-rc2.zip
python -m unittest discover -s tests
python -m rehop report
~~~

The installer checks the archive digest, configurations and tensor bytes. Each adapter retains the original 224 tensors. The configuration uses the public base model identifier. See the [selector documentation](selector.md) for details.

## Reproduction scope

Follow the [setup instructions](../README.md#start-on-cpu) to obtain MQuAKE-Remastered, the pinned EAIR files and the Wikidata5M aliases. Run `prepare` before `samples`. Base models are downloaded separately. The release covers CF-RM and T-RM. External baseline implementations and the TRACK-Wiki evaluation are outside its scope.

See the [verification record](verification.md) for the checks performed and the [license map](../THIRD_PARTY.md) for attribution and third-party terms.
