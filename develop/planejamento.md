# Planejamento — pydaltoolbox (próximos passos)

Somente o que vem a seguir. O que já foi feito está em `historico.md`; a norma canônica de
paridade em 3 camadas (Design/API, Comportamental e Documentação/Exemplos — idêntica nos 5 repos
Python) está em `parity.md`; e os resultados/mapeamento específicos deste pacote estão em
`parity_result.md`. Ao concluir um passo, mover o relato para `historico.md` e atualizar este
arquivo.

**Estado de partida:** `pydaltoolbox` **1.4.737** (Production/Stable, em `origin/main`). O marco
`1.0.0` (estabilização/freeze da API pública) foi alcançado e publicado a partir da `1.0.707`;
todo o daltoolbox portado com exemplos 1:1 R↔Python (107=107), 225+ testes verdes e `ruff` limpo.
Atualização institucional `CEFET/RJ → UFCIRJ` aplicada. Ver `historico.md`.

## Pendente — uniformização da paridade R↔Python

As **Fases A, B, C, D e F** da uniformização de paridade (agora consolidada em `parity.md` §11)
foram concluídas nos quatro repositórios (`pydaltoolbox`, `pytspredit`, `pydaltoolboxdp`,
`pyharbinger`). O único item em aberto é:

- **Fase E** — `dalheimdall`: concluir o rollout de paridade R↔Python (detectores de janela grande
  `psi/cosine/eikmeans/mmqt`, `greedyks/qts`, `llr2`; torch `aedd/studd`; adaptação; e
  `parity.md`). Ver `dalheimdall/develop/parity.md §6`.

(Os passos de exemplos/doc são dev-only — sem release PyPI, pois não mudam o código do pacote.
Mudanças de código continuam exigindo bump de versão nos dois arquivos e release, com autorização.)

## (passos seguintes, conforme necessário)
Continuar o ciclo de qualidade (mais paridade, exemplos e ajustes que o Eduardo pedir) em releases
`1.x`. Cada um move seu relato para `historico.md`.

---

## Convenções permanentes (valem em todo passo)
- **Docstrings obrigatórias:** Teoria + `References:` (paper/autor original) + `Porting:`
  (`Mirrors <arquivo>.R. Fidelity: exact|approximate|adapted`). Para back-implementation com
  ganho, citar o paper (não o pacote substituído) e descrever a inovação (++) com evidência.
  ⛔ **Proibido**: "native implementation", "not a wrapper of X", "no external dependency",
  alfinetadas — a remoção de dependência vai na **mensagem de commit**, não na docstring.
- **Bug em qualquer lado → corrigir nos dois** (pedir OK antes de editar o R).
- **Branches:** trabalhar em `main`; sem branches órfãs.
- **Autoridade de documentação e paridade:** seguir `parity.md` (§4) e `parity.md`
  (fontes canônicas de todo o ecossistema DAL, inclusive para os pacotes R).
- **Versionamento conduzido pelo Python (Boeing):** `pydaltoolbox` lidera a sequência Boeing
  (sempre ao menos uma sequência à frente do R `daltoolbox`, salvo quando já adiante). A cada
  atualização do R no CRAN, o R sobe para igualar a versão Python vigente; o próximo avanço volta
  a iniciar no Python.
- **Deploy:** bump nos **dois** arquivos de versão (`pyproject.toml` **e**
  `src/pydaltoolbox/__init__.py`). `twine upload` e push ao `daltoolbox` (repo CRAN) podem ser
  bloqueados pelo auto-mode → se o Eduardo autorizar na sessão, tentar de novo; senão deixar
  pronto (`dist/`, commit local) e ele publica/empurra. Verificar sempre com o endpoint
  versionado `pypi.org/pypi/pydaltoolbox/<ver>/json` (o agregado fica em cache).
- **Ambiente R:** rodar de arquivo `.R` via `Rscript --vanilla` (não `-e` inline); segfaults
  intermitentes → reexecutar/isolar. `devtools::document()` regenera NAMESPACE/man.
- **Gráficos:** retorno `matplotlib.axes.Axes`; paleta CVD-safe de `viz/_helpers` quando
  `colors=None`; exports lazy PEP 562.
- **Ritual de paridade committada (Fase F2):** toda nova família em qualquer dos cinco ports
  nasce já com gerador em `develop/parity/` (`<fam>.R` no Perfil R ou `<fam>_reticulate.R` no
  Perfil D), referência committada `<fam>_ref.json` e guarda R-free
  `tests/test_quality_<fam>.py` com `skipif(not _REF.exists(), ...)`.
- **Extensões de curso:** o que depende de lib externa sem correspondência limpa (ex.: GGally)
  vai para `C:\Git\eogasawara\datamining` (`codes/`, R + Python), carregado por `source`/`exec`
  da URL publicada no GitHub.
