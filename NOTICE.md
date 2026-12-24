# Notices

Uses RustingStrata by Vasyl Trefilov.

RustingStrata is Copyright (c) 2026 Vasyl Trefilov. This derivative is
distributed under the terms in LICENSE.md, including its restrictions on resale
of the engine and its attribution requirements. Third-party components retain
their own licenses. The original author does not endorse this fork.

The imported tree includes local changes to prompt preparation, tokenization,
streaming metrics and their tests. This fork also disables the upstream release
updater while its own distribution mechanism is being designed.

The compatibility fixture `tests/fixtures/nemotron-cascade3-chat-template.jinja`
is from NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (Hugging Face model repository,
revision `6598d93`), distributed under the accompanying
[OpenMDW-1.1 license](tests/fixtures/nemotron-cascade3-chat-template.LICENSE).
No model weights are distributed. The runtime uses the checkpoint's own template.
The native reference implementation uses the public NVIDIA architecture
description and llama.cpp Nemotron-H tensor conventions as technical references.
