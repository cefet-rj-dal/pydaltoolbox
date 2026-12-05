# Kickoff — pydaltoolbox / ecossistema DAL: próximo passo = Fase E (`dalheimdall`)

Cole numa conversa limpa para continuar. Brief curto; o detalhe está nos arquivos abaixo.

## Leia primeiro
- `develop/planejamento.md` — próximos passos e convenções permanentes (docstrings, deploy, R,
  gráficos, ritual de paridade committada).
- `develop/parity-uniformizacao.md` — plano transversal de uniformização da paridade R↔Python nos
  cinco ports (`pydaltoolbox`, `pytspredit`, `pydaltoolboxdp`, `pyharbinger`, `dalheimdall`).
- `develop/historico.md` — histórico consolidado até a `1.4.707`.
- `develop/mapeamento.md` — tabela R↔Python (`daltoolbox` ↔ `pydaltoolbox`, pendências zeradas).

## Estado
- Última release pydaltoolbox: **1.4.707** (Production/Stable, em `origin/main`).
- Exemplos 1:1 R↔Python (107=107), 237 testes verdes, `ruff` limpo.
- Uniformização da paridade R↔Python: **Fases A, B, C, D e F concluídas** nos quatro repos
  (`pydaltoolbox`, `pytspredit`, `pydaltoolboxdp`, `pyharbinger`). No `pydaltoolbox`, os geradores
  R (`featsel.R`, `patterns_apriori.R`, `transforms.R`) já emitem diretamente os `*_ref.json`.

## Próximo = Fase E no `dalheimdall` (ver `parity-uniformizacao.md`)
Concluir o rollout de paridade R↔Python no `dalheimdall` (`c:\Git\dal\dalheimdall`, roteiro em
`dalheimdall/develop/parity.md §6`):
- Detectores de janela grande (`psi`/`cosine`/`eikmeans`/`mmqt`, `greedyks`/`qts`, `llr2`).
- Detectores torch (`aedd`/`studd`) e camada de adaptação.
- Criar `dalheimdall/develop/mapeamento.md`.

> Ao concluir um passo: mover o relato para `historico.md`, atualizar `planejamento.md`,
> `parity-uniformizacao.md` e este `nextprompt.md`.
