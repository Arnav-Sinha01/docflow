# Replay data

`session.json` is a review session recorded from a running DocFlow service by `scripts/record_replay.py`. The documents, extracted fields, check results and review history are the service's own API answers; the script adds only the path to each photo.

The receipt photos in `img/` are from the test split of CORD-v2 (Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", 2019, Clova AI Research, https://github.com/clovaai/cord), shared under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). They are resized and saved as JPEG; nothing else is changed. The dataset's authors blurred shop names, addresses and other details before release.
