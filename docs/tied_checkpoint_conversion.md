# Prepare a tied checkpoint offline

Run this from the repository root with the [pinned CPU environment and built extensions](development.md). Use a trusted, completed
train stage. Pin its manifest SHA-256 independently before conversion. Never load untrusted
checkpoints. A checksum from the same untrusted source cannot establish authenticity, and
PyTorch's restricted loader still accepts inputs that can exhaust memory.

```bash
python -m scripts.convert_tied_checkpoint \
  --train-dir "$PARENT_TRAIN" --manifest-sha256 "$REGISTERED_TRAIN_SHA256" \
  --passes 2 --output-dir "$NEW_BUNDLE"
(cd "$NEW_BUNDLE" && sha256sum --check SHA256SUMS)
```

Keep the printed digest of `SHA256SUMS` with the conversion revision and the run record.
Verify that digest and all four listed files before use. Choose an unused destination outside
the run and checkout, in an existing directory on a filesystem that supports hard links. The converter refuses existing destinations.
An interrupted conversion can leave incomplete files. Preserve them for inspection and rerun
into a fresh directory. A complete conversion includes three checkpoints, `conversion.json`
and `SHA256SUMS`. There is no loop stage manifest.

## What changes

The supported source is a complete v20 fixed-width transformer with 8 or 12 layers on the
scratch line's flat NAdamW, ZClip and bias-corrected EMA recipe after warmup. The source
revision must be clean. The converter checks the pinned manifest and the digests of the three
checkpoint files it reads. Other stage artifacts such as replay and metrics are outside this check.

Use the original checkpoints as the single-pass control. Choose two or three total passes
through the middle four blocks. The raw and playing checkpoints get the same v21 architecture
and zero-valued extra-pass gates. Shared Smolgen weights remain shared. The optimizer groups
are reconstructed in the new Trainer's order. Each active parameter retains its own moments
and clock, even if that clock predates the current run. The unused auxiliary heads have no
slots. The new gate vector has no weight decay and acquires its first slot on its first gradient.

The original step, scheduler, ZClip and torch RNG records survive. CUDA RNG records are
copied without installation. The float64 EMA accumulator gains zero gate entries with
unchanged generation, decay and update count. The converter checks the original published
average against the bias-corrected carry. The lineage record includes the source and output
digests and clock readings.

## Before a continuation

Conversion alone does not establish reset-free training. Generation-zero checkpoint
initialization resets trainer and schedule counters, plays the raw network and does not
carry the previous EMA into generation one. A continuation must explicitly verify the
same-generation fork on both arms, including replay and run lineage, exact optimizer and
scheduler restoration, the first collect's averaged weights and the next phase's EMA carry.
Use v21-capable training, collection and arena code. Tied checkpoints do not support AOT.
