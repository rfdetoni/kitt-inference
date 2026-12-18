# Pendências do KITT Inference

Atualizado em 18/12/2026. Este documento é um plano de trabalho, não uma afirmação de que os itens abaixo funcionem. O pedido original detalhado está em `PROMPT_CONTINUACAO.md`; a solicitação posterior do usuário permite HTTP na LAN e prevalece sobre a exigência anterior de HTTPS. Os resultados já obtidos e suas limitações estão em `docs/kitt-validation.md`.

**Implementação experimental:** há código de sessões e integração da preparação canônica. Os testes locais do estado de sessão, da preparação incremental e os 69 testes de servidor passaram; o teste de servidor exercita criação, duas revisões, replay, conflito de revisão e exclusão com um modelo sintético. O protocolo ainda não é anunciado em `/props`, não passou pelos vetores C01–C10 nem pelos testes de rede real e não deve ser considerado concluído. As rotas experimentais existem e podem receber chamadas: não devem ser consideradas estáveis. A identificação aleatória de carregamento é usada internamente para invalidação; o fingerprint semântico permanece desconhecido (`null`).

## Estado atual confirmado

- O iniciador local `/home/toni/Área de trabalho/iniciar-kitt-inference.sh` oferece MiniCPM5, Qwen4 e Fable Q4_K_M. O iniciador é específico desta máquina e não integra o repositório. O Fable usa também a tabela PLE do segundo shard Qwen4 existente; seus pesos e essa dependência precisam estar disponíveis para iniciá-lo.
- O iniciador usa HTTP autenticado por padrão na LAN. `KITT_LAN_PROTOCOL=https` habilita HTTPS; a descoberta mDNS atual só anuncia o modo HTTPS. A API de inferência propriamente dita fica em loopback, atrás de `tools/kitt_tls_proxy.py`. Em HTTP, chave e conteúdo passam em texto claro: usar apenas rede confiável. Não expor a porta na internet.
- MiniCPM5, Qwen4 e Fable responderam a pedidos curtos via HTTPS usando CUDA. MiniCPM5 também respondeu via HTTP de um contêiner em namespace de rede separado. Nenhum desses testes substitui um teste de outra máquina física, um teste longo de contexto ou uma avaliação de qualidade.
- O anúncio e a retirada mDNS foram testados com Avahi; o teste automatizado é opt-in. A ponte possui testes locais de HTTP/HTTPS e autenticação. A chave atual é compartilhada, não um sistema completo de credenciais individuais.
- `/props` não anuncia sessões (`session_protocols: []`). A integração experimental de `src/incremental.rs` ainda não comprova equivalência completa ou reuso seguro de KV.
- Os perfis dev/test desativam incremental e debug info. `cargo clean --profile dev` removeu os artefatos antigos e os gerados no último teste; o próximo build precisará recompilá-los. `target/release` e os modelos não foram removidos.

## Prioridade 1 — sessões `kitt-session/1`

Esta é a principal funcionalidade solicitada que continua ausente. Não anunciá-la em `/props` até que a implementação completa e os testes passem.

### Contrato e estado

- [ ] Implementar `POST /v1/sessions` com `{model, request_id}`; criar ID opaco de alta entropia, revisão inicial zero, fingerprint, janela real e TTL. Criar de modo idempotente por principal e request ID, sem carregar implicitamente outro modelo.
- [ ] Implementar `POST /v1/sessions/{id}/generate` com `{base_revision, request_id, append, generation}`. O primeiro append traz o snapshot autorizado; os seguintes trazem apenas mensagens novas. Aceitar inicialmente texto e contrato shell/final, rejeitando explicitamente campos e opções não suportados, sem descartar dados silenciosamente.
- [ ] Associar a sessão a principal, pesos, tokenizer, template, opções de renderização e versão do formato. O servidor é autoridade da revisão e dos tokens físicos; o cliente KITT mantém tarefa, permissões, workspace, efeitos e histórico lógico recuperável.
- [ ] Permitir uma geração ativa por sessão. Validar dono antes de revelar estado. Verificar request ID e digest do corpo antes da revisão: replay idêntico retorna o último resultado confirmado sem nova inferência; mesmo ID com corpo diferente retorna 409; geração em andamento retorna `in_flight`; revisão antiga retorna `revision_conflict`.
- [ ] Confirmar entrada e resposta completa atomicamente, avançando uma revisão por geração. Uma resposta com `finish_reason=length` pode ser confirmada como texto truncado, mas não autoriza executar uma ação truncada. Limitar tamanho da resposta e manter ao menos o último replay dentro de quota.
- [ ] Implementar `POST /v1/sessions/{id}/cancel` por request ID e `DELETE /v1/sessions/{id}` idempotente para o dono. Cancelamento, exclusão, expiração, unload e troca de modelo devem impedir commit tardio e não contaminar o próximo pedido.
- [ ] Aplicar TTL monotônico e quotas por principal, corpo, mensagens, tokens, fila, memória, replay e tempo. Não oferecer listagem global de sessões. Retornar erros 400/401/404/410/413/422 `context_overflow`/429/409 conforme o caso sem revelar sessão de outro dono.

### Geração, streaming e recuperação

- [ ] Integrar sessões ao mesmo caminho de geração e sampling de Chat Completions. O estado lógico não deve reservar um KV completo enquanto ocioso; associar slots físicos a dono e geração, reutilizando o escalonador/parking sem starvation.
- [ ] Implementar rollback seguro. Se o estado físico não for reversível, descartar o sufixo/slot e reconstruir a partir do histórico confirmado, incluindo posições, KV, estado recorrente/híbrido e sampler. Não clonar o KV inteiro por pedido.
- [ ] Emitir SSE com `choices[].delta` provisórios, seguido de um único evento terminal após o commit com revisão, uso, timings e finish reason, e então `[DONE]`. Suportar fragmentação de UTF-8/JSON; não repetir conteúdo nem contar métricas duas vezes.
- [ ] Após queda de conexão, permitir replay do mesmo ID/corpo dentro do prazo e espera limitada se a geração ainda estiver ativa. Se sessão sumir ou histórico for editado/compactado, criar outra com snapshot consistente sem repetir efeitos externos.
- [ ] Testar os vetores C01–C10 do prompt: revisões e append; perda do terminal e replay; concorrência; ID com corpo alterado; cancelamento; expiração/restart/troca de modelo; quotas e isolamento; SSE/UTF-8; compactação; equivalência com transporte completo. Demonstrar duas sessões intercaladas, duas continuações sem retransmitir transcript e ausência de crescimento por pelo menos 1.000 ciclos.

## Prioridade 2 — caminho canônico de prompt

- [ ] Integrar preparação completa e incremental em um único caminho do servidor, mantendo fallback integral para Jinja dependente do futuro, assistant aberto, mudanças de sistema/ferramentas/thinking e qualquer fronteira não comprovada.
- [ ] Demonstrar fronteiras seguras de renderização e tokenização para uma família real usada pelo KITT, incluindo merges BPE, normalização e tokens especiais. Não presumir que concatenar IDs seja equivalente ao encode integral.
- [ ] Vincular o estado também ao modelo/fingerprint e às opções de renderização, além da identidade de tokenizer já adicionada. Comparar tokens e posições com o estado físico, incluindo rollback e estado recorrente; diferenciar tokens amostrados, texto exibido e texto reintroduzido pelo template.
- [ ] Expandir testes diferenciais para cortes aleatórios, Unicode combinado, acentos, emoji, CRLF, strings de tokens especiais, JSON, código, mensagens vazias, EOS, stop, thinking, gramática e limites. Medir CPU, memória e latências entre 8K e 64K antes de ativar uma otimização.

## Prioridade 3 — LAN, credenciais e operação

- [ ] Testar HTTP autenticado a partir de outra máquina física na mesma rede: acesso por IP, descoberta de endereço, chave válida/inválida, streaming, cliente desconectado, firewall e reinício. Testar HTTPS com cadeia/SAN válidos em outra máquina e registrar resultados; contêiner isolado no mesmo host não basta.
- [ ] Decidir e implementar descoberta para HTTP se necessária; hoje mDNS anuncia somente HTTPS. Qualquer anúncio HTTP deve indicar corretamente o transporte e não revelar modelos privados, chaves ou conteúdo. URL direta deve funcionar sem multicast. Respeitar a escolha explícita do usuário de permitir HTTP local; HTTPS continua opção disponível.
- [ ] Implementar credenciais locais por cliente: criação, listagem por identificador, revogação, armazenamento de verificador seguro e identidade separada do segredo rotativo. A ponte atual e o iniciador usam uma chave compartilhada; documentar política de sessões em caso de revogação. Auditar permissões/ACL de Linux e Windows, sem expor segredos em argumentos ou logs.
- [ ] Completar status barato e fiel (`ready`, `busy`, `loading`, `idle_unloaded`, `draining`, `unavailable`), fingerprint semântico, janela e limites reais; retornar `null` quando desconhecido. Validar autenticação e limites, saturação, 429 e 503 com `Retry-After`, upload lento, desconexão e clientes lentos.
- [ ] Avaliar HTTP keep-alive e framing seguro; a ponte atual usa uma requisição por conexão. Respeitar limites de corpo/cabeçalhos e prazos sem bloquear a inferência. Não abrir rotas de administração, arquivos, UI, shell ou troca de pesos no listener de inferência.
- [ ] Documentar e testar execução Linux/Windows, systemd e contêiner; fornecer configuração de dois servidores e cliente sem GPU, com endereço acessível, porta publicada, limites de multicast e diretórios privados. O exemplo atual no README cobre um cliente direto.
- [ ] Executar os vetores R01–R12 do prompt, incluindo duas máquinas/instâncias, TLS/SAN inválido sem envio de segredo, colisão de identidade, diretórios separados, ausência de multicast, ocupação/afinidade, revogação e isolamento. Identificar claramente testes simulados.

## Prioridade 4 — memória, KV, desempenho e builds

- [ ] Medir memória física e VRAM para `--ctx`, `--kv`, `--chunk`, `--cache-ram`, `--prompt-cache` e paralelismo: pesos, KV, estado recorrente, staging, scratch, gráficos e experts. Comparar parking/restauração com prefill e testar pressão de memória com cliente ativo e sessões ociosas.
- [ ] Se houver persistência de estado sensível, exigir opção explícita e diretório privado; validar dono, fingerprints de pesos/tokenizer/template, arquitetura, layout KV, backend e versão. Tratar truncamento, overflow e checksum, usar escrita atômica e quota. Não restaurar autoridade de sessão após restart nem persistir reasoning por padrão.
- [ ] Antes de modificar MoE, medir hits/misses, transferências, espera e custo líquido por camada e fase; comparar baseline e `--fixed-experts` com qualquer proposta. Não omitir experts, alterar top-k nem requantizar para apresentar ganho.
- [ ] Avaliar especulação n-gram/MTP apenas em modelos e backends compatíveis; medir propostas, aceites, rollback e tempo líquido, respeitando seed, grammar, stop e cancelamento. Não carregar outro modelo por padrão na GPU de 6 GiB nem ativar otimização sem benefício reproduzível.
- [ ] Medir builds limpos e incrementais, inclusive custo de limpar cache após compilar. Preservar o compromisso pedido: `target/debug` pequeno e limpeza de artefatos temporários após o build; qualquer espaço adicional temporário deve ser removido sem apagar modelos ou o executável necessário.

## Validação e entrega

- [ ] Executar os gates adequados após implementação: `cargo build --release --locked`, testes necessários, `cargo clippy --locked --all-targets -- -D warnings`, `cargo fmt --all -- --check`, `git diff --check` e ajuda real de `serve`/`bench`. O usuário pediu manter apenas testes extremamente necessários; não criar testes que apenas espelhem implementação.
- [ ] Completar testes de release e comparações pareadas CPU/GPU, com versão, SHA, modelo/quantização, contexto, KV, chunk, backend, driver, seed e condições registrados. Usar A/B e B/A, caches isolados e pelo menos cinco repetições por cenário viável; para p95 buscar 30 e informar amostras menores. Não confundir latência de rede com GPU.
- [ ] Medir tarefas completas, primeiro texto, sucesso, bytes, tokens, reuso ponderado `sum(cached_tokens)/sum(prompt_tokens)`, RAM/VRAM e falhas; produzir resultados brutos sanitizados e resumo reproduzível. Metas de economia do prompt são experimentais, não resultados já obtidos.
- [ ] Rever instaladores, migração e documentação de identidade/licença e compatibilidade; preservar aviso `Uses RustingStrata by Vasyl Trefilov`, licença e backends existentes. Uma distribuição atualizável exige origem própria e integridade verificável.
- [ ] Antes de declarar funcionamento completo, confirmar modelo/fingerprint, concorrência, cancelamento, recuperação, isolamento, rede real e gates; registrar resultados que não puderem ser executados e os riscos restantes. Não afirmar paridade ou 100% com base em smoke tests curtos.
