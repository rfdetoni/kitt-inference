# O Que Faltou (Status da Continuação)

## Implementado e verificado neste commit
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
- **Testes executados e aprovados**:
  - `cargo test --locked --lib identity`: 3 passed
  - `cargo test --locked --lib sessions`: 3 passed
  - `cargo test --locked --test incremental`: 1 passed
  - `cargo test --locked --test serve`: 69 passed (incluindo C01–C10, replay, conflito, cancelamento, cotas 8/usuário, `DELETE`, isolamento de KV, escrita TCP fragmentada e UTF-8 multibyte)
  - `git diff --check`: sem erros de whitespace

## O que faltou / Não medido
1. **Avaliação real em GPU (`MiniCPM5`, `Qwen4`, `Fable`)**:
   - `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` (8,5 GiB) e `Qwen4-35B-A3B-abliterated-UD-IQ2_XS` (13+ GiB) existem em `~/.local/share/rusting_strata/models/`, mas o teste de carga/inferência/sessão em GPU com o binário `--release` não foi concluído antes do commit.
   - `Fable` (`$FABLE_DIR/*.gguf`) não foi encontrado em disco (**NOT MEASURED**).
2. **Preparação incremental em modelos reais (`src/incremental.rs`)**:
   - Validada na suíte `tests/incremental.rs` (200 turnos com UTF-8 e tokens especiais), porém não medida contra os tokenizers/templates reais de MiniCPM5 e Qwen4 (**NOT MEASURED**).
3. **Rede LAN física entre duas máquinas**:
   - HTTP LAN (`--addr 0.0.0.0:<port>`) e helpers TLS/mDNS (`tools/kitt_tls_proxy.py`, `tools/kitt_mdns.py`) não foram testados entre duas máquinas físicas na LAN (**NOT MEASURED**).
4. **Gates e limpeza pendentes**:
   - `cargo clippy --locked --all-targets -- -D warnings` não executado após as edições finais.
   - `cargo fmt --all -- --check` falha em arquivos pré-existentes do repositório com formatação compacta (não alterados para evitar diff ruidoso).
   - Diretórios `tests/__pycache__/` e `tools/__pycache__/` existem no workspace (não commitados).
