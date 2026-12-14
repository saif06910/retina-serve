# Retina Serve model card

**Research and portfolio project only. Not a medical device and not for clinical use.**

The API wraps the [Retina Shift research classifier](https://github.com/saif06910/retina-shift/blob/main/MODEL_CARD.md). Its version and full artifact identifier accompany each response. The explicit fixture mode uses synthetic-image brightness and identifies itself with a fixture version. Load only artifacts you built or verified through a trusted source. The local file checksum checks artifact consistency.

The service accepts bounded single-frame JPEG or PNG images and returns the calibrated benchmark score plus a deferral flag. It exposes in-process operational counters and a score histogram. Histograms reflect model executions and exclude cache hits. A score histogram compares pipelines or traffic mixes and cannot establish changes in clinical accuracy. Data, weights, and input images are excluded from source control and the container build context. The local demo uses a generated drawing.
