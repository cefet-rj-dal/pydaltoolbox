# Kickoff — pydaltoolbox / ecossistema DAL: próximo passo = Fase E (`dalheimdall`)

Cole numa conversa limpa para continuar. Brief curto; o detalhe está nos arquivos abaixo.

## Leia primeiro
- `develop/planejamento.md` — próximos passos e convenções permanentes (versionamento Boeing
  conduzido pelo Python, deploy, R, gráficos, ritual de paridade committada).
- `develop/parity.md` — **norma canônica de paridade em 3 camadas** (Design/API, Comportamental,
  Documentação/Crédito/Exemplos — idêntica nos 5 ports Python).
- `develop/parity_result.md` — **resultados de execução** deste pacote (mapeamento R↔Python,
  matriz de veredictos e auditoria de documentação/exemplos).
- `develop/historico.md` — histórico consolidado até a `1.4.747`.

## Estado
- Releases Python no ar no PyPI (+1 Boeing sobre o R): `pydaltoolbox 1.4.747`,
  `pytspredit 2.0.777`, `pydaltoolboxdp 1.10.727`, `pyharbinger 2.2.787`, `dalheimdall 1.5.737`.
- Arquitetura de documentação fechada: `develop/parity.md` (norma idêntica nos 5 repos) +
  `develop/parity_result.md` (execução por repo).

## Próximo = Fase E no `dalheimdall`
Concluir o rollout de paridade R↔Python no `dalheimdall` (`c:\Git\dal\dalheimdall`, roteiro em
`dalheimdall/develop/parity_result.md`):
- Detectores de janela grande (`psi`/`cosine`/`eikmeans`/`mmqt`, `greedyks`/`qts`, `llr2`).
- Detectores torch (`aedd`/`studd`) e camada de adaptação.

> Ao concluir um passo: mover o relato para `historico.md`, atualizar `planejamento.md`,
> `parity_result.md` e este `nextprompt.md`.
