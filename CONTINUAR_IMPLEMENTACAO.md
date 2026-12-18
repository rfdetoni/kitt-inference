# Continuação da implementação

Estado em 18/12/2026: a implementação de sessões neste repositório é **experimental e incompleta**. As rotas existem, mas `/props` não anuncia `kitt-session/1`. O binário de release instalado no computador não foi recompilado para incluir estas alterações.

## Próximos passos

1. Concluir e validar o contrato em [PENDENCIAS.md](PENDENCIAS.md), especialmente os vetores C01–C10: cancelamento durante prefill e decode, perda de conexão antes e depois do commit, replay, concorrência, TTL, troca de modelo, isolamento, cotas e SSE fragmentado. Verificar explicitamente que o estado físico e o KV não contaminam outro pedido.
2. Substituir o fingerprint desconhecido (`null`) por uma identidade semântica estável que cubra pesos, tokenizer, template e opções relevantes. A identidade aleatória de carregamento existente serve apenas à invalidação interna.
3. Verificar a integração incremental contra renderização e tokenização integrais em modelos reais e casos de Unicode, especiais, thinking e fronteiras BPE. Medir custo, memória e reuso antes de anunciar o recurso.
4. Avaliar suporte de sessões nos backends e modelos reais do iniciador; testar MiniCPM5, Qwen4 e Fable na GPU disponível. O teste com modelo sintético não comprova compatibilidade com eles.
5. Testar HTTP autenticado de outra máquina na mesma LAN e, separadamente, HTTPS e mDNS quando usados. HTTP é permitido por solicitação do usuário, mas expõe chave e conversas na rede. Os testes em contêiner usam outro namespace, não outra máquina física.
6. Completar credenciais individuais, revogação, métricas, limites e documentação operacional; consultar também o contrato detalhado em [PROMPT_CONTINUACAO.md](PROMPT_CONTINUACAO.md). A autorização posterior para HTTP na LAN prevalece sobre o requisito antigo de HTTPS obrigatório.
7. Após corrigir as pendências, executar os gates pertinentes, atualizar [PENDENCIAS.md](PENDENCIAS.md) e [docs/kitt-validation.md](docs/kitt-validation.md), compilar o release e testar o iniciador. Limpar artefatos temporários de desenvolvimento após compilar, preservando o executável e os modelos.

## Verificação disponível

Passaram o teste do estado de sessões, o teste de preparação incremental e os 69 testes de servidor. O teste de servidor com modelo sintético cobre criação, duas revisões, replay sem nova contagem de inferência, conflito de revisão e exclusão. Isso não comprova o protocolo completo, segurança sob concorrência, paridade de saída, desempenho ou operação de sessões com GPU.

O teste de estado também cobre cancelamento durante a preparação do prompt. O servidor verifica novamente o cancelamento antes de iniciar o prefill; ainda são necessários testes de cancelamento durante prefill e decode em inferência real.

IDs de gerações confirmadas continuam reservados durante a sessão: o último permite replay idêntico, e a reutilização de IDs anteriores retorna conflito. O teste HTTP cobre essa política sequencialmente; ainda falta validá-la sob concorrência.
