# Local validation in progress

This report describes the current working tree, which is not a release. It does not establish remote, session, GPU, or Windows support.

- Upstream control: `17ee1277dbd792b0b070b016f5e3f20f67efed6e` (RustingStrata 1.8.5), independently checked out under `.kitt-work/control` and built with `cargo build --release --locked`.
- Fork base: `7deb30ff399c71a916df140b09dc43e4efa2ce5b` plus the uncommitted changes in this working tree. Candidate also built with `cargo build --release --locked`.
- Toolchain: rustc 1.99.0 (b940084d7 2026-09-28); native target CPU. Both builds used the checked-in Cargo configuration and two build jobs.
- Host: Intel Core i3-9100F, four logical CPUs, 26 GiB RAM; NVIDIA GeForce RTX 2060, 6144 MiB, driver 620.73.04. Graphics processes were active, so no new GPU comparison was run.
- Authorized model SHA-256: `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523`, MiniCPM5-15B-A2.5B-Q4_K_M. No other model was downloaded.
- A CPU-only candidate smoke run completed one prefill and one decode token with this model. It ran alongside compilation, so its throughput is not a benchmark or parity result.
- A separate sequential CPU-only smoke benchmark used the same model, two threads, context 128, eight prompt tokens, four generation tokens and three repetitions, with no compilation running. Both binaries reported 0.5 prefill and 0.4 decode tokens/s, rounded to one decimal place. This short run does not establish numerical or performance parity.
- The focused server integration suite passed 69 tests after HTTP request-line hardening. Its unoptimized build and run took 47.20 seconds with four build jobs and an existing temporary target cache; the cache was removed afterward. A broader release test run was interrupted at the user's request, so it is not a completed gate.
- Release executable sizes: upstream 152,165,992 bytes; candidate 152,161,720 bytes. Binary size is not an inference performance measurement.
- Server integration test: 69 passed with `cargo test --locked --test serve`. The incremental preparation unit test passed, but the helper is not connected to the server, so this is not evidence of session operation or end-to-end parity.
- Clippy with `-D warnings` failed on both trees: 745 `error:` lines for control and 746 for candidate. The extra diagnostic concerns `src/chat.rs`, unchanged from the fork base; it predates this continuation. The errors prevent the strict run from reaching every target. Candidate `cargo clippy --locked --all-targets -- -A warnings -W clippy::all` completed as a compilation check, not a strict lint pass.
- `cargo fmt --all -- --check` failed on both trees (164,203 output lines in control, 169,407 in candidate). No mass formatting was applied.
- A clean candidate development target used 862 MiB after the server test and all-target Clippy compilation check; its debug executable was 42.5 MiB. The existing `target/debug` held 30 GiB of accumulated artifacts and its executable was 445.4 MiB. These directory totals are not a controlled comparison: the old directory contains accumulated work. The new profiles disable debug information and incremental compilation; existing artifacts were preserved.

Full release tests, representative paired CPU inference, GPU inference, physical LAN/mDNS, session vectors C01–C10 and network vectors R01–R12: **NOT MEASURED / NOT YET VALIDATED**. Logs from these local attempts are under `.kitt-work/` and may include compiler output. They are not a substitute for the requested sanitized benchmark artifacts.
