# O Que Faltou (Status da Continuação)

## Implementado e verificado
- **Protocolo `kitt-session/1` (`src/serve/sessions.rs`, `src/serve.rs`, `src/main.rs`)**:
  - Anúncio de `"session_protocols": ["kitt-session/1"]` em `GET /props` quando o modelo está carregado e pronto.
  - Isolamento físico de KV cache: `cache_owner` e `rollback_owner` de sessões usam bit 63 = `1`, disjuntos de `Keys::who` (mascarado para 63 bits).
  - Cancelamento durante prefill (`Runner::chat_cancellable` e `Client.cancel`) e decode (`POST /v1/sessions/{id}/cancel`), sem commit e com limpeza de runner em erro.
  - Espera limitada (`REPLAY_WAIT = 5s` via `Condvar`) para replay idempotente de requisição idêntica ainda em andamento.
  - Validação de `generation.max_tokens` (`0` -> `400 invalid_request`; `> 2048` -> `413 session_limit`).
  - Métricas (`kitt_inference_requests_total` e `log`) adiadas até `ticket.commit` ter sucesso (replays não contam nova inferência).
- **Fingerprint semântico (`src/identity.rs`, `src/gguf.rs`, `src/main.rs`, `src/serve.rs`)**:
  - `Sha256` zero-dependência (FIPS 180-4) validado com vetores NIST (`identity`: 3 testes).
  - `Gguf::hash_identity` sobre quantidade/tamanhos de shards e header+metadata+tensor-table.
  - `semantic_model_fingerprint` (`"sha256:<hex>"`) exposto em `/v1/models`, `/v1/models/{id}`, `/props` e `POST /v1/sessions`.
- **Documentação**: `docs/protocol/v1.md` criado.
- **Build & Avaliação GPU (`target/release/kitt-inference`, RTX 2060 6 GiB)**:
  - `cargo build --release --locked`: 0 erros (`target/release/kitt-inference`, `--help` e `serve --help` OK).
  - `MiniCPM5-15B-A2.5B-Q4_K_M` (`--backend cuda --mtp 0 --kv q5 --ctx 4096 --chunk 4096`): load `0.51s`, `/props` anunciou `kitt-session/1` + `sha256:...`, 2 turnos (`38.69s` e `59.13s`) + replay sem incrementar `kitt_inference_requests_total`.
  - `Qwen4-35B-A3B-abliterated-UD-IQ2_XS` (`STRATA_KV_HOST=all --kv q4 --ctx 4096 --chunk 256 --prefill-cpu --spec-type suffix --reasoning-effort low --thinking-budget 1024`): load `1.01s`, `/props` anunciou `kitt-session/1` + `sha256:51f1b096...`, turno (`79.55s`) + replay sem incrementar `kitt_inference_requests_total`.
  - `Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF-Q4_K_M` (`--ple` IQ2_XS shard 2, mesmos flags do Qwen4): load `1.01s`, `/props` anunciou `kitt-session/1` + `sha256:2823d1e0...`, turno (`77.33s`) + replay sem incrementar `kitt_inference_requests_total`.
- **Testes automatizados**:
  - `cargo test --locked --lib identity`: 3 passed
  - `cargo test --locked --lib sessions`: 3 passed
  - `cargo test --locked --test incremental`: 1 passed
  - `cargo test --locked --test serve`: 69 passed (incluindo C01–C10)
  - `git diff --check`: sem erros de whitespace

## O que faltou / Não medido
1. **Preparação incremental em modelos reais (`src/incremental.rs`)**:
   - Validada na suíte `tests/incremental.rs` (200 turnos com UTF-8 e tokens especiais), porém não medida contra os tokenizers/templates reais de MiniCPM5, Qwen4 e Fable (**NOT MEASURED**).
2. **Rede LAN física entre duas máquinas**:
   - HTTP LAN (`--addr 0.0.0.0:<port>`) e helpers TLS/mDNS (`tools/kitt_tls_proxy.py`, `tools/kitt_mdns.py`) não foram testados entre duas máquinas físicas na LAN (**NOT MEASURED**).
3. **Gates globais do repositório**:
   - `cargo clippy --locked --all-targets -- -D warnings` reporta 748 lints pré-existentes no repositório (`src/host_attn.rs`, `src/backend.rs`, `src/vulkan/mod.rs`, `src/gpu_model.rs`, etc.).
   - `cargo fmt --all -- --check` falha em arquivos pré-existentes do repositório com formatação compacta (não alterados para evitar diff ruidoso).
