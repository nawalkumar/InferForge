# InferenceBench examples

## CPU demo (no GPU)

From the InferForge repository root:

```bash
bash projects/02-inference-bench/examples/demo_cpu.sh
```

### Expected shape of output

Exact latency numbers vary by host. You should see:

1. `inferforge-bench 0.1.0` (or the installed package version).
2. An `inspect` listing that includes workload `synthetic-matmul` and backend `cpu` available.
3. A `benchmark` summary with `status: completed`, `backend: cpu`, `device: cpu`, and `accounting: … completed=20 …`.
4. A `report` reprint of the same run from the written JSON.

This demo is **not** Colab T4 hardware evidence. Accepted hardware artifacts live in
[`../evidence/m10-rerun-02/`](../evidence/m10-rerun-02/).

## Colab / CUDA

Use the M10 entry point (requires NVIDIA GPU + optional torch / nvidia-ml-py):

```bash
python projects/02-inference-bench/validation/m10_hardware_validation.py \
  --output-dir /tmp/inferforge-m10-evidence \
  --matrix-size 256 \
  --measurement-iterations 20
```

Or open `../notebooks/colab_t4_validation.ipynb` on a Colab T4 runtime.
