# Relatório e plano de uniformização da paridade R↔Python

> **Escopo.** Análise dos testes de paridade entre as versões R e Python dos ports do
> workspace e proposta de uniformização. Cobre os **cinco** ports Python:
> `pydaltoolbox` (← `daltoolbox`), `pytspredit` (← `tspredit`), `pydaltoolboxdp`
> (← `daltoolboxdp`), `pyharbinger` (← `harbinger`) e `dalheimdall` (← `heimdall`).
> Entrega (1) um relatório de **como a paridade é feita hoje** em cada um, (2) o diagnóstico
> das **não-uniformidades** e (3) um **plano de uniformização completa**. Documento vive em
> `pydaltoolbox/develop/` por ser este o repositório que concentra a metodologia canônica
> (`parity.md`). É transversal aos cinco ports.

---

## 1. O que foi analisado

Varredura das pastas `develop/` e `tests/` dos cinco ports Python e das pastas
`develop/parity/` dos pacotes R correspondentes: documentos de metodologia (`parity.md`),
artefatos de geração de referência (geradores R + referências) e guardas de regressão
(`tests/test_quality_*.py`).

| Port Python   | Pacote R      | guardas `test_quality_*` | `parity.md` | `develop/parity/` no repo Python | Formato da referência | Relação |
|---------------|---------------|-------------------------:|:-----------:|:--------------------------------:|-----------------------|---------|
| **pydaltoolbox**  | daltoolbox    | 6  | ✔ (canônico, 10 §) | ✔ | **JSON `<fam>_ref.json`** gerado por `<fam>.R` (+ behavioral guards) | reimplementação |
| **pytspredit**    | tspredit      | 9  | ✔ (deriva do canônico) | ✔ | **JSON `<fam>_ref.json`** carregado em runtime | reimplementação |
| **pydaltoolboxdp**| daltoolboxdp  | 11 | ✔ (3-gates, PT)    | ✔ | **JSON `<fam>_ref.json`** + gates `*_reticulate.R` | **delegação (reticulate)** |
| **pyharbinger**   | harbinger     | 7  | ✔                  | ✔ | **JSON `<fam>_ref.json`** + geradores `<fam>.R` | reimplementação |
| **dalheimdall**   | heimdall      | 1  | ✖ **(ausente)**    | ✖ | paridade contra **`scipy`/força-bruta**, não contra R | reimplementação |

**Descoberta principal:** o padrão **"JSON `<fam>_ref.json` committado no próprio repo Python
+ gerador `<fam>.R`"** já é a **maioria (3 de 5, ou 4 contando o dp com sua variante de
delegação)**. Os dois fora-do-padrão são **`pydaltoolbox`** (CSV no repo R + valores embutidos)
e **`dalheimdall`** (sem paridade R nenhuma). A uniformização é, portanto, menos "inventar um
padrão" e mais **"trazer os dois retardatários para o padrão que já é de facto"**.

---

## 2. Relatório — como a paridade é feita hoje

A metodologia conceitual é comum e está bem escrita em `pydaltoolbox/develop/parity.md` (o
"backbone" para o artigo): congelar o input em formato neutro, comparar o **invariante de
decisão** por família, classificar cada divergência (exata / benigna estocástica / benigna
numérica / default-fraco / estrutural / defeito real), corrigir defeitos **dos dois lados** e
trancar o resultado com uma guarda. A divergência está na **implementação dos artefatos** e,
num caso (dp), na **natureza da relação** R↔Python.

### 2.1 pydaltoolbox — "referência no repo R, valor embutido na guarda" (retardatário)

- Geradores de paridade (produtor Python `*.py` + consumidor R `*_samesplit.R` + CSVs
  congelados + CSVs de saída `out_py_*`/`out_r_*`) **vivem no repo R** `daltoolbox/develop/parity/`.
- `pydaltoolbox/develop/` tem só o `parity.md`; **não há** `develop/parity/`.
- As guardas `tests/test_quality_*.py` **não carregam referência externa**: embutem os valores
  verificados em R no próprio código (ex.: `r_first_rows = np.array([...])` no PCA) ou
  re-derivam a expectativa do lado Python.
- 6 famílias: regression, classification, clustering, feature_selection, patterns, transforms.
- Pontos frágeis: rastreabilidade (referência em outro repo), typo `regression_diabetes_sameplit.R`,
  produtor de regressão sem `.py` committado.

### 2.2 pytspredit — "JSON committado no próprio repo" (conforme)

- Tudo em `pytspredit/develop/parity/`: gerador `<fam>.R` + `<fam>_ref.json` committado +
  inputs congelados (`tsd.csv`, `logistic.csv`).
- Guardas carregam o JSON em runtime e parametrizam sobre as configs (ex.:
  `test_quality_normalization.py` lê `normalization_ref.json`, 8 configs, `atol=1e-9`).
- 9 famílias; matriz autoritativa em `parity.md §6`, legenda padronizada de 9 veredictos.
- "Ritual de paridade committada" a partir da 0.6.0; backfill M3 concluído.

### 2.3 pyharbinger — "JSON committado no próprio repo" (conforme)

- `pyharbinger/develop/parity/` com geradores `<fam>.R` + `<fam>_ref.json` para 7 famílias
  (anomalies, changepoints, clustering_mv, core, datasets, ensemble_online, symbolic_mp).
- Mesmo contrato de guarda do pytspredit. **Já está no padrão-alvo** — serve de segunda
  confirmação de que o padrão JSON-no-repo-Python é o de facto.

### 2.4 pydaltoolboxdp — "paridade de delegação (reticulate), 3 gates, bit-exato" (o mais rigoroso)

Este é o caso que o próprio nome esconde: `daltoolboxdp` (R) **não reimplementa** — ele
**delega para o Python** (`pydaltoolboxdp`) via `reticulate`, sobre o mesmo motor `torch`.
Justamente por ser delegação, **os dois lados têm de dar o mesmo resultado**, então a barra é
*mais rígida*, não mais frouxa. O protocolo tem **três gates** (`develop/parity.md`):

1. **Legado → classe nova**: enquanto o backend embarcado existia, mesma entrada/arquitetura/
   seed/épocas contra ele e contra a classe nova. Referência congelada em `<fam>_ref.json`.
2. **Python direto → R/reticulate**: chamar a mesma classe publicada pelos dois caminhos;
   diferença aqui é defeito de **ponte/conversão**. Exercido pelos `*_reticulate.R` (no repo R
   `daltoolboxdp/develop/parity/`, exceto `events_reticulate.R`, que está no repo Python).
3. **Resultado científico**: invariante da família (latente, reconstrução, previsão, eventos).

- Tolerâncias: **bit-a-bit (`0.0`)** ou exato (`1e-7`) — muito mais estritas que os guards
  estocásticos dos ports de reimplementação. (Conv1D legado: máx. 1 ULP = `5.96e-8`.)
- 11 guardas `test_quality_*` + `test_autoencoder/supervised/timeseries/events`; referências
  JSON em `pydaltoolboxdp/develop/parity/`. Já tem log de revalidação isolada (2026-11-28).
- **Já segue o padrão JSON-no-repo-Python**; o que ele acrescenta é a **categoria "delegação"**
  (gate 2 reticulate + tolerância bit-exata), que o modelo uniforme precisa prever como perfil.

### 2.5 dalheimdall — "sem paridade R; compara contra scipy" (o maior buraco)

- **Não há** `develop/parity.md`, `develop/parity/`, nem geração de referência a partir do R.
- A única guarda, `tests/test_quality_detectors.py`, mistura três coisas: (1) higiene de
  docstring/contrato (frases proibidas, `Parameters:`/`References:`/`Porting:`, exports,
  contagem de exemplos), (2) contrato de detector (`fit`/`reset_state`, `drifter_output`), e
  (3) "paridade" matemática contra `scipy`/força-bruta (IKS vs `ks_2samp`, `ks_sf` vs `kstwo`,
  `cosine_score` vs força-bruta).
- O item (3) é útil como **invariante matemático adicional**, mas **não é paridade R↔Python**:
  o pacote R `heimdall` (v1.5.717, ~30+ detectores) existe e poderia ser referência, mas nunca
  foi usado. Não há garantia versionada de que `DfrDdm`/`DfrHddm`/`DfrAdwin`/`DfrKswin`/…
  reproduzam os detectores R.

---

## 3. Diagnóstico das não-uniformidades

| # | Eixo | pydaltoolbox | pytspredit | pydaltoolboxdp | pyharbinger | dalheimdall |
|---|------|---|---|---|---|---|
| 1 | Local dos artefatos | **repo R** | próprio repo ✔ | próprio repo ✔ | próprio repo ✔ | inexistente |
| 2 | Formato da referência | CSV + embutido | JSON ✔ | JSON ✔ | JSON ✔ | nenhum (scipy) |
| 3 | Carga na guarda | embutida | `json.load` ✔ | `json.load` ✔ | `json.load` ✔ | n/a |
| 4 | Nome do gerador R | `<fam>_samesplit.R` (+typo) | `<fam>.R` ✔ | `<fam>_reticulate.R` | `<fam>.R` ✔ | — |
| 5 | `parity.md` | canônico EN | deriva EN | 3-gates PT | ✔ | **ausente** |
| 6 | Matriz + legenda | §10, prosa | §6 + 9 símbolos ✔ | matriz 3-gates ✔ | ✔ | ausente |
| 7 | R-free em runtime | sim (embutido) | sim ✔ | sim ✔ | sim ✔ | sim (não usa R) |
| 8 | Referência = R? | sim | sim | sim (delegação) | sim | **não (scipy)** |

**Resumo.** (a) `pydaltoolbox` guarda a referência em **outro repositório** e **embute valores**
no teste, quebrando a auto-contenção que os outros três têm; (b) `dalheimdall` **não tem
paridade R**; (c) a legenda/idioma dos `parity.md` não é uniforme (EN vs PT; prosa vs símbolos);
(d) o `pydaltoolboxdp` introduz legitimamente uma **segunda categoria** (delegação) que o modelo
uniforme precisa nomear, em vez de tratar como exceção.

---

## 4. Modelo-alvo uniforme (proposta)

Consolidar o **padrão JSON-no-repo-Python** (já usado por pytspredit, pyharbinger e
pydaltoolboxdp) como canônico nos cinco ports, com **dois perfis de tolerância** segundo a
relação R↔Python:

- **Perfil R — reimplementação** (pydaltoolbox, pytspredit, pyharbinger, dalheimdall): R e
  Python são implementações independentes → tolerância **ligada ao mecanismo** (exact ≤1e-9
  determinístico; near-exact; backend; stochastic frouxo).
- **Perfil D — delegação/ponte** (pydaltoolboxdp): R delega para Python via reticulate → **os
  dois têm de coincidir**, logo tolerância **bit-exata/`1e-7`** + **gate extra reticulate**
  (python-direto vs R-reticulate) para pegar defeitos de conversão de ponte.

Ambos os perfis compartilham a **mesma estrutura**:

```
<pyrepo>/
  develop/
    parity.md                 # metodologia (deriva do backbone) + matriz + legenda comum
    parity/
      README.md               # tabela família→gerador→ref→guarda + comando de regeneração
      <familia>.R             # gerador R (reimplementação)  OU
      <familia>_reticulate.R  # gate de ponte (delegação)
      <familia>_ref.json      # referência COMMITTADA (R-free em runtime)
      <input>.csv             # input(s) congelado(s)
  tests/
    test_quality_<familia>.py # carrega <familia>_ref.json, parametriza, compara
    test_quality_contract.py  # higiene docstring/contrato (separada da paridade numérica)
```

Regras uniformes:

1. **Local**: artefatos sempre no **próprio repo Python**, em `develop/parity/`. O gerador `.R`
   mora no lado Python e faz `load_all`/`import` do pacote R por caminho.
2. **Formato**: referência em **JSON committado** (`<fam>_ref.json`), carregada em runtime.
3. **Nomenclatura**: gerador `<fam>.R` (reimpl.) ou `<fam>_reticulate.R` (delegação);
   referência `<fam>_ref.json`; guarda `tests/test_quality_<fam>.py`. Sem `_samesplit`, sem typos.
4. **Guarda**: `skipif(not _REF.exists())` + `parametrize` sobre as configs do JSON + tolerância
   pelo **perfil** (mecanismo para R; bit-exato para D).
5. **`parity.md`** nos cinco, derivando do backbone, cada um com **matriz autoritativa**
   (família → invariante → veredicto → evidência → guarda/gerador) e a **mesma legenda de
   veredictos** (exact / near-exact / backend / stochastic / quality / value-wise / ++ / ✨ / 🐞,
   mais **bridge-exact** para o perfil D).
6. **Separar** higiene de docstring/contrato da paridade numérica (um `test_quality_contract.py`),
   seguindo o que o heimdall hoje mistura.
7. **Referência = R fixado** sempre que houver contraparte; `scipy`/força-bruta apenas como
   invariante matemático adicional, nunca substituto da paridade R.

---

## 5. Plano de uniformização (por passos, ao estilo `planejamento.md`)

Cada passo é release de **qualidade** (não quebra API) e segue a disciplina "corrigir defeito
dos dois lados, perguntando ao Eduardo antes de editar o R".

### Fase A — formalizar o padrão canônico (esforço baixo) — **FEITA**
- **A1. ✔** Padrão JSON-no-repo-Python eleito; **dois perfis (R / D)** declarados no cabeçalho
  de cada `parity.md`, apontando para este documento como padrão.
- **A2. ✔** `develop/parity/README.md` criado em **pytspredit, pyharbinger, pydaltoolboxdp** (e
  também em pydaltoolbox, já com a nota de migração), com a tabela família→gerador→ref→guarda.
- **A3. ✔** Cabeçalho padronizado nos quatro `parity.md`; perfil **D (bridge-exact)** declarado
  no dp. (Refinamento completo da legenda de 9 símbolos dentro de cada matriz: pendente, menor.)

### Fase B — pydaltoolbox: migrar para JSON auto-contido (esforço médio) — **FEITA**
> **Refinamento descoberto na execução.** Os 6 guards do pydaltoolbox são de **dois tipos**:
> (a) com **valores R embutidos** (feature_selection: conjuntos; patterns: itemsets/regras;
> transforms: linhas do PCA + colunas do categ) → viram JSON; e (b) **comportamentais frouxos**
> (regression/classification/clustering e os casos lasso/stepwise-binomial) que **por design não
> fixam valor R** (threshold "bate baseline / não degenera") → **ficam como estão**. "Converter
> as 6 famílias para JSON" aplica-se só às do tipo (a).
- **B1. ✔** Geradores movidos de `daltoolbox/develop/parity/` → `pydaltoolbox/develop/parity/`
  (6 produtores `.py` + `transforms_compare.py` + 6 consumidores R). `<fam>_samesplit.R` → `<fam>.R`;
  typo `regression_diabetes_sameplit.R` corrigido; a versão antiga de split-próprio preservada como
  `regression_diabetes_ownsplit.R` (artefato §2). Caminhos de leitura de CSV reapontados para
  pydaltoolbox; `load_all("c:/Git/dal/daltoolbox")` mantido (exercita o pacote R). Inputs
  congelados copiados; produtores compilam.
- **B2. ✔ (tipo a)** Criados `feature_selection_ref.json`, `patterns_ref.json`,
  `transforms_ref.json` em `pydaltoolbox/develop/parity/`, extraídos dos valores R já verificados.
- **B3. ✔ (tipo a)** Os 3 guards refatorados para **carregar o JSON** (19 testes de qualidade
  verdes, ruff limpo); os guards do tipo (b) permanecem comportamentais, como manda a metodologia.
- **B4. ✔** `daltoolbox/develop/parity/README.md` reescrito: aponta a migração para o port,
  preserva o resumo dos 3 defeitos corrigidos no lado R. `out_*.csv` git-ignored no pydaltoolbox.
- **B5. ✔** `parity.md §10` reescrito com a legenda comum de veredictos e a matriz keyed por
  guarda/gerador em `develop/parity/` (referência `transforms_samesplit.R` corrigida para
  `transforms.R`).
- **B2-full. ✔** `featsel.R`, `patterns_apriori.R` e `transforms.R` ligados para emitir
  diretamente `feature_selection_ref.json`, `patterns_ref.json` e `transforms_ref.json` via
  `jsonlite::write_json` (executados via `Rscript --vanilla`; valores idênticos). Os 3 guards
  JSON (`test_quality_feature_selection/patterns/transforms.py`) padronizados com `_load()` +
  `pytest.mark.skipif(not _REF.exists(), ...)`.

### Fase C — pydaltoolboxdp: formalizar (esforço baixo) — **FEITA**
- **C1. ✔** Conforme (JSON no repo Python, 3 gates, bit-exato). Cabeçalho Perfil D,
  `develop/parity/README.md` e legenda de veredictos compartilhada (`bridge-exact` / `exact` /
  `✨` / `🐞`) adicionados ao `parity.md`.
- **C2. ✔** Convenção dos `*_reticulate.R` documentada no `develop/parity/README.md`: referências
  JSON ficam no repo Python (runtime R-free); gates reticulate de classes `daltoolboxdp` ficam no
  repo R `daltoolboxdp/develop/parity/` (precisam do pacote R instalado); `events_reticulate.R`
  permanece em `pydaltoolboxdp/develop/parity/` por orquestrar contratos R que vivem no `harbinger`.

### Fase D — pyharbinger: alinhamento fino (esforço mínimo) — **FEITA**
- **D1. ✔** Conforme (`develop/parity/README.md` + cabeçalho Perfil R). Legenda de veredictos
  de `parity.md §6` alinhada à legenda compartilhada dos ports DAL.

### Fase E — dalheimdall: criar a paridade R↔Python do zero (esforço alto) — **INICIADA**
- **E1. ✔** `dalheimdall/develop/parity.md` escrito (perfil R, derivando do backbone), com os
  invariantes por família de detector de *drift* e a matriz (família error-based preenchida,
  demais como rollout M-E2…E5).
- **E2. ✔ (error-based)** Invariante definido e validado: **saída numérica por passo ≤1e-9** +
  **vetor de decisão de drift exato** (+ primeiro-drift e `drifted`). (Descoberta estrutural:
  `fit()` guarda só a coluna numérica nos dois lados; a flag vem de `update_state()`.)
- **E3. ✔ (error-based)** `dalheimdall/develop/parity/` criado: `error_stream.csv` congelado +
  `error_based.R` (`load_all` do heimdall, R 4.5.0) → `error_based_ref.json` **gerado de verdade**
  (ddm/eddm/hddm; drift @84/@112/@88).
- **E4. ✔ (error-based) / rollout** `tests/test_quality_error_based.py` criado (6 testes verdes,
  carrega o JSON, compara numérico ≤1e-9 + drift exato). **Achado 🐞:** 5 docstrings da família
  error-based prometiam uma coluna `drift` inexistente → corrigidos (`DfrDdm/Eddm/Hddm/Ecdd/Cusum`).
  A separação do `test_quality_detectors.py` em `test_quality_contract.py` + guardas por família,
  e os checks vs scipy como invariante adicional, ficam no rollout (M-E5).
- **E5. (rollout em andamento)** **M-E2 ✔** (ECDD/CUSUM exatos, na `error_based.R`); **M-E3
  parcial ✔** (ADWIN/PageHinkley exatos, `univariate.R` + `univariate_ref.json` +
  `test_quality_univariate.py`; 14 testes de paridade verdes no total). Falta: LBDD/MCDD
  (backend Levene/Shapiro R≠scipy), KSWIN/PADD (estocástico), e as famílias sketch/multivariate/
  structural/statistical/adaptação (M-E4), mais o split do `test_quality_detectors.py` (M-E5).
  Roteiro em `dalheimdall/develop/parity.md §6`. **`dalheimdall` agora está pip-instalado
  (editável)** — os guards rodam sem `PYTHONPATH=src`. **M-E4 avançado ✔**: committed exatos —
  multivariate `kldist`, sketch `iks` (exact-under-seed), statistical `onlinebcp`, structural
  `dde` (JS). **M-E5 ✔**: `test_quality_detectors.py` dividido em `test_quality_contract.py`
  (higiene+contrato) e `test_quality_math.py` (invariantes vs scipy). **Backend/estocástico ✔**:
  LBDD descobriu-se **exato** (Levene R==scipy, ~1.3e-15) e MCDD **backend** (Shapiro batem; o
  `comparison_p` e o passo-de-início divergem) — `backend.R` + `test_quality_backend.py`;
  KSWIN/PADD deferidos (RNG cross-language / rede neural). **13 detectores com paridade R real.**
  Falta: janela-grande (psi/cosine/eikmeans/mmqt, greedyks/qts, llr2), torch (aedd/studd),
  adaptação, e um `mapeamento.md` do dalheimdall.

### Fase F — transversal (esforço baixo, fecha a uniformização) — **FEITA**
- **F1. ✔** Idioma uniforme `_REF` + `_load()` + `pytest.mark.skipif(not _REF.exists(), ...)`
  adotado nos guards JSON-backed (dispensa arquivo utilitário duplicado entre os cinco repos).
- **F2. ✔** Checklist permanente de paridade adicionado às convenções de `planejamento.md`: toda
  nova família nasce já com gerador (`<fam>.R` ou `<fam>_reticulate.R`) + `<fam>_ref.json` +
  guarda `tests/test_quality_<fam>.py` (o "ritual de paridade committada", generalizado aos cinco).

---

## 6. Decisões que dependem do Eduardo

1. ~~**Confirmar o canônico** = JSON-no-repo-Python com dois perfis (R / D).~~ **FEITO** (oficializado em A–D/F).
2. ~~**Autorizar a migração** dos artefatos de `daltoolbox/develop/parity/` → `pydaltoolbox/
   develop/parity/` e as edições no README do repo R (Fase B4).~~ **FEITO** (autorizado e executado).
3. ~~**Localização dos `*_reticulate.R`** do dp (Fase C2).~~ **FEITO** (documentada a convenção:
   JSON no repo Python; gates `daltoolboxdp` no repo R; `events_reticulate.R` no Python por
   orquestrar contratos do `harbinger`).
4. **Prioridade do heimdall** (Fase E): único item restante da uniformização — continuar o rollout
   dos detectores de janela grande (`psi/cosine/eikmeans/mmqt`, `greedyks/qts`, `llr2`), torch
   (`aedd/studd`), adaptação e `mapeamento.md`.
