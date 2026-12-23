# CUDA K/V precision and attention dispatch qualification

The native backend stores K and V independently. Throughput and quality depend
on the exact model and machine, not a universally best format. The opt-in
`calibrate-kv` command compares selected pairs on one CUDA device. It does not
modify the model or server, download models, or apply its recommendation.

Prepare a local JSON panel with representative raw IDs from the exact
checkpoint's tokenizer. Include diverse tasks and multiple context depths,
including around 2K if comparing default attention dispatch. Illustrative IDs:

~~~json
{"prompts":[[1,2,3],[2,3,4]],"max_tokens":16}
~~~

~~~sh
kitt-inference calibrate-kv --model local.gguf --panel token-panel.json \
  --device 0 --ctx 4096 --chunk 256 --candidate f16:q8 \
  --candidate q8:f16 --candidate q8:q8 --candidate f16:f16@grouped
~~~

- Loads plain dense Qwen3 in fresh processes, one arm at a time, without
  drafts, host KV, windowing or prefix reuse. It refuses fallback, mismatch
  and unsupported geometry. Q4/Q5/Q2 and Turbo formats may be tested explicitly;
  Turbo requires a 128-aligned head dimension.
- A separate cold F16 process produces the reference. Other arms compare
  full-vocabulary logits from native prefill (batched where selected by the
  runtime) and the real greedy forward continuing from that prefill's cache.
  The continuation teacher-forces the reference IDs, including end-of-sequence
  in the comparison. Default quality limits: per-position KL(F16‖candidate)
  ≤0.01 and maximum absolute logit delta ≤0.5. Both the GPU greedy result and
  the separate serial path must also preserve exact raw IDs.
- Each prompt warms once, then measures median prefill and native greedy
  decode. Any single prompt with a prefill or decode regression beyond the
  limit (5% by default) disqualifies the arm. Among eligible arms, the smallest
  actual allocated K/V buffer wins, breaking ties by median relative latency.
  A precision-neutral dispatch candidate needs at least 5% latency improvement.
  KV allocation excludes weights, workspace, scratch and driver overhead.
- `head` and `grouped` select the existing one-head and GQA CUDA kernels
  through `STRATA_ATT_GQA_MIN`. The grouped override requires an actual SM 7.5+
  GPU and a GQA model. There is no new kernel or per-layer mixed format here.
- Bounded to 8 distinct prompts, 64 generation IDs per prompt, 65,536
  aggregate input IDs and 256 MiB of temporary full-logit trace. Per-arm
  timeout is enforced. The trace is kept in a random private temporary
  directory and deleted on normal completion/handled failure. The report
  contains no prompt content, token IDs or logits.

If an arm qualifies, apply its reported K and V flags manually (for example
`--k f16 --v q8`) only to the same checkpoint, CUDA device, build, context
and workload shape. If intentionally adopting an attention override, set
the reported `strata_att_gqa_min` in the server process too. Remeasure real
task latency before enabling these flags in production. A small panel
cannot guarantee numerical equivalence on unseen inputs or concurrent
traffic. If F16 doesn't fit, qualify at a smaller context or on a device
where the reference fits. Do not extrapolate performance across GPU
architectures. No recommendation is made on an unmeasured baseline.


## Quick KV placement qualification

The placement mode compares GPU-only KV, a half-host suffix, and all-host KV for the **same** local Qwen3 dense checkpoint on one CUDA device. Model weights stay on the GPU. Stop other inference processes using that GPU before the test. The built-in panel uses two deterministic, context-shaped token workloads, short decode runs and warmed median timings. For example, match the planned serve configuration:

```sh
kitt-inference calibrate-kv --model model.gguf --placement --kv q8 \
  --device 0 --ctx 4096 --chunk 512 --vram-margin-mib 512 --persist

kitt-inference serve --model model.gguf --gpu --backend cuda --device 0 \
  --ctx 4096 --chunk 512 --vram-margin 512 --kv q8
```

Use `--kv f16` for an F16 cache. `--persist` is explicit and only accepts the built-in panel and strict quality thresholds. The recommendation requires exact raw token parity, bounded full-logit drift and a meaningful latency improvement, with no phase regression beyond the threshold. All-host must beat every valid compared placement. If GPU-only fails due to VRAM shortage, a successful half-host reference can qualify an all-host winner; the report explicitly avoids claiming a speed gain over an unmeasured GPU-only baseline. If only full host fits, that is a capacity diagnostic, not a performance qualification. The default allocator may still recover a memory shortage without a performance profile.

The placement profile is stored atomically in the KITT Inference calibration cache. It applies only to a matching checkpoint, CUDA device identity, CPU/thread configuration, engine version/build, context, chunk, cache precision and VRAM margin. No profile is applied to incompatible settings; explicit `STRATA_KV_HOST` or `KITT_INFERENCE_IGNORE_CALIBRATION=1` overrides it. A later failed profile allocation returns to the ordinary adaptive memory policy. The quick comparison runs only when requested, not at every server startup. It compares KV placement, not all-model CPU execution. Results remain hardware- and workload-specific.
