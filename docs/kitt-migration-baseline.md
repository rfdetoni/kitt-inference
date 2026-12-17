# Import baseline

- Source: `17ee1277dbd792b0b070b016f5e3f20f67efed6e`, version 1.8.5;
  the imported working tree also contains uncommitted local changes.
- Destination before import: `981f83905fdf0d2777dc83d499b18680ce816558`.
- Linux x86_64, rustc 1.99.0, cargo 1.99.0; 26 GiB RAM, RTX 2060 6 GiB.
- Existing source release binary: 152256352 bytes; `--version` reports
  `rustingstrata 1.8.5`. This pre-existing binary was not rebuilt as a clean
  baseline, so its provenance and timing cannot be established here.
- GPU memory in use at inspection: 5731 MiB; inference was not run to avoid
  disturbing the operator's workload. Startup, RAM, inference and performance
  baseline: NOT MEASURED.
- The imported server's default bind is 127.0.0.1:8080 and the upstream server
  help describes one request at a time unless `--parallel` is used.

The prior tree has incremental-tokenization tests and instrumentation, but no
operational session protocol. No performance or protocol parity is claimed.

The candidate now uses package and executable `kitt-inference` version 0.1.0,
Rust crate `kitt_inference`, and `KITT_INFERENCE_MODEL` in model tests. The
default model and expert-cache directories use `kitt-inference`; existing
upstream directories are left untouched. Remaining identity changes are not
yet complete.
