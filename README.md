# Predicting Stellar Class

![Predicting Stellar Class](img/image_s6e6.jpeg)

Classificação 3-classes (GALAXY / QSO / STAR) de observações do Sloan Digital Sky Survey (SDSS).
Competição Kaggle — *Predicting Stellar Class*.

---

## 1. Resultado Final

| Modelo Campeão           | OOF bal_acc | LB Pública (Kaggle) | Δ vs baseline V5 |
|--------------------------|-------------|---------------------|------------------|
| **V18 — Heteroscedastic Powell** | **0.96641** | **0.96709** | **+0.00039** |

- Submissão final: `champion/submission18_v18_hetero_powell.csv`
- Scripts e artefatos isolados em `champion/`.
- Arquitetura: **V13 (V5 × 5 seeds)** + recalibração Powell **por bin de redshift** (quantile, n=5).

---

## 2. O Desafio

A tarefa é classificar cada observação fotométrica do SDSS como **GALAXY**, **QSO** (quasar) ou **STAR** (estrela), a partir de magnitudes em 5 filtros (`u, g, r, i, z`), redshift e features auxiliares (tipo espectral, população galáctica, coordenadas).

- **Tipo**: classificação supervisionada multiclasse (3 classes).
- **Métrica**: **balanced accuracy** — média aritmética da *recall* por classe. Importante porque o dataset é **moderadamente desbalanceado** (≈65% GALAXY / 20% QSO / 14% STAR) e a métrica penaliza modelos que ignorem a classe minoritária.

### Dados

Arquivos em `data/`:

| Arquivo       | Linhas    | Colunas | Observações |
|---------------|-----------|---------|-------------|
| `train.csv`   | 577.347   | 12      | Inclui `spectral_type` e `galaxy_population` (features extras) |
| `test.csv`    | 247.435   | 11      | Sem o label `class` |
| `origin.csv`  | 100.000   | 18      | Dataset SDSS original, **sem** `spectral_type` nem `galaxy_population` |

Colunas-chave: `u, g, r, i, z` (magnitudes nos 5 filtros fotométricos), `redshift`, `alpha`/`delta` (ascensão reta / declinação), `spectral_type` (O/B, A/F, G/K, M), `galaxy_population` (Red_Sequence, Blue_Cloud), `class` (target).

---

## 3. EDA — Principais Achados

1. **Distribuição de classes**: GALAXY 377.480 / QSO 117.143 / STAR 82.724 — desbalanceada, justifica métrica balanceada e calibração por classe.
2. **Redshift é o feature mais discriminativo**: STARs têm z ≈ 0, GALAXIES médio, QSOs alto. Mas há **sobreposição forte em z baixo** entre GALAXY e STAR — gargalo do problema.
3. **Cores fotométricas** (`u-g`, `g-r`, `r-i`, `i-z`) compõem o "locus" do diagrama cor-cor. Diferentes classes ocupam regiões estatisticamente distinguíveis, mas com regiões de transição ambíguas.
4. **`spectral_type` e `galaxy_population`** são features altamente informativos (presentes em **100%** do train).
5. **Adversarial validation**: AUC ≈ 0.4998 ⇒ **train e test vêm da mesma distribuição**. Não há covariate shift; importance weighting morto como estratégia.
6. **Diagnóstico de erros (V6)**:
   - 53% dos erros são GALAXY→STAR em redshift baixo (z̄ ≈ 0.08).
   - 24% são GALAXY→QSO em redshift alto (z̄ ≈ 0.92).
   - Bin de menor redshift (Q1): taxa de erro 9.94%, **4–6× pior** que os demais.
   - **GALAXY recall é o gargalo** consistente do pipeline.

Este último ponto motivou diretamente o V18: shifts de Powell **por bin de redshift** em vez de um único shift global.

---

## 4. Pipeline do Modelo Campeão (V18)

O V18 é construído em camadas sobre a base V5. Cada etapa abaixo é um bloco isolado e cacheável.

```
                ┌───────────── Camada 0: Feature Engineering ─────────────┐
                │  37 features: magnitudes, redshift, cores, curvatura,    │
                │  interações z×cor, espectral, dm_proxy, etc.             │
                └───────────────────────────┬──────────────────────────────┘
                                            │
       ┌────────────────────────────────────┼────────────────────────────────────┐
       │ Camada 1: Base Learners (5-fold CV × 5 seeds = 25 modelos por algoritmo)│
       │   • LightGBM     • XGBoost      • CatBoost                              │
       └────────────────────────────────────┬────────────────────────────────────┘
                                            │
                ┌───────────────────────────▼──────────────────────────────┐
                │ Camada 2: Calibração Isotônica (por classe, em OOF)      │
                └───────────────────────────┬──────────────────────────────┘
                                            │
                ┌───────────────────────────▼──────────────────────────────┐
                │ Camada 3: Locus + Extras                                 │
                │  centróides em (u-g, g-r, r-i, i-z, log z) + qso_cut etc │
                └───────────────────────────┬──────────────────────────────┘
                                            │
                ┌───────────────────────────▼──────────────────────────────┐
                │ Camada 4: Meta-modelo LGB (5-fold sobre os 9 probs        │
                │           calibrados + 3 distâncias + 9 extras)          │
                └───────────────────────────┬──────────────────────────────┘
                                            │
                ┌───────────────────────────▼──────────────────────────────┐
                │ Camada 5: Multi-seed Averaging (V13)                     │
                │   Pipeline acima rodado 5× com seeds [42,7,2024,13,1337] │
                │   e meta-OOFs/test médios                                │
                └───────────────────────────┬──────────────────────────────┘
                                            │
                ┌───────────────────────────▼──────────────────────────────┐
                │ Camada 6: Heteroscedastic Powell (V18)                   │
                │   Shifts de log-probabilidade por bin de redshift        │
                │   (quantile, n=5) — 10 parâmetros via scipy Powell       │
                └───────────────────────────┬──────────────────────────────┘
                                            ▼
                                    argmax ⇒ submissão
```

### 4.1 Camada 0 — Feature Engineering

A partir das 11 colunas brutas, construímos 37 features:

- **Clipping**: magnitudes `u, g, r, i, z` clipadas em quantis 1%/99% do *train* (proteção contra outliers e contra leak de tails do `origin`).
- **Encoding**: `spectral_type` → ordinal `{M:0, G/K:1, A/F:2, O/B:3}`; `galaxy_population` → binário.
- **Cores**: todas as diferenças par-a-par entre filtros (`u-g, g-r, r-i, i-z, g-i, u-z, u-r, g-z`).
- **Agregados**: `mean_mag, std_mag, max_mag, min_mag, mag_range` sobre os 5 filtros.
- **Curvatura espectral**: segundas diferenças (`u-2g+r, g-2r+i, r-2i+z`) — proxy para forma da SED.
- **Transformações de redshift**: `clip(z, 0, ∞)`, `log(1+z)`, `z²`, `is_neg_z`.
- **Interações**: `z × spectral`, `z × pop`, `(u-g) × spectral`, `(g-r) × spectral`, `z × (u-g)`, `z × (g-r)`.
- **Proxy de módulo de distância**: `dm_proxy = 5·log(1+z) + mean_mag`.

### 4.2 Camada 1 — Base Learners

Para cada uma das 5 seeds em `[42, 7, 2024, 13, 1337]`, treinamos 3 GBTs em **5-fold StratifiedKFold**, gerando 25 modelos por algoritmo. Em cada fold:

| Modelo    | Hiperparâmetros principais |
|-----------|----------------------------|
| LightGBM  | `n_est=2000, lr=0.05, num_leaves=255, min_child=30, subs=0.9, colsamp=0.9`, early stop 50 |
| XGBoost   | `n_est=2000, lr=0.05, max_depth=8, min_child_weight=5, tree_method=hist`, early stop 50 |
| CatBoost  | `iters=2000, lr=0.05, depth=8, l2_leaf_reg=3.0`, early stop 50 |

NaNs em `spectral_type`/`galaxy_population` são tratados nativamente pelos GBTs.

**Saída por seed**: 3 arrays de probabilidades OOF (1 por modelo, shape `(N_train, 3)`) + 3 arrays de probabilidades para test (média sobre os 5 folds).

### 4.3 Camada 2 — Calibração Isotônica

Para cada (modelo × classe), ajustamos uma **regressão isotônica** sobre as probabilidades OOF contra os labels binarizados (`y == c`). Aplicamos a mesma função no test. Após calibrar, renormalizamos por linha para que as 3 classes somem 1.

**Por quê**: GBTs entregam scores mas não probabilidades calibradas. A isotônica é não-paramétrica, monotônica, e robusta a quantidades de classes desbalanceadas.

### 4.4 Camada 3 — Locus Features

Padronizamos `(u-g, g-r, r-i, i-z, log z)` com um `StandardScaler` ajustado no train. Computamos o **centróide de cada classe** nesse espaço 5-D e, para cada linha, a **distância euclidiana** a cada um dos 3 centróides. Adicionamos um indicador `qso_cut` (corte clássico em astronomia: `u-g < 0.6 AND g-r < 0.5`).

**Saída**: 3 distâncias + 9 features extras (`redshift_log, spectral_enc, pop_enc, mean_mag, u_g, g_r, r_i, i_z, qso_cut`).

### 4.5 Camada 4 — Meta-modelo LGB

Empilhamos para cada linha:
- 9 probabilidades calibradas (3 modelos × 3 classes)
- 3 distâncias do locus
- 9 features extras

Total ≈ **21 dimensões**. Treinamos um LGBMClassifier raso (`num_leaves=31, max_depth=5, n_est=500, early_stop=30`) em 5-fold sobre essa matriz, gerando `meta_oof` e `meta_test`.

**Por quê meta**: o LGB meta aprende a combinação **não-linear** ótima dos 3 base learners e das features de locus. Substituí-lo por LogReg cai 0.001 (V9). Removê-lo cai 0.0002 (V8). É o componente que extrai o sinal residual.

### 4.6 Camada 5 — Multi-seed Averaging (V13)

Rodamos a pipeline acima **5×** com seeds diferentes e tiramos a média de `meta_oof` e `meta_test`.

**Por quê 5 seeds e não mais**:
- 3 seeds (V12): +0.00016 LB sobre V5.
- 5 seeds (V13): +0.00020 LB sobre V5 — ganho de apenas +0.00004 sobre V12.
- Ratio Δ_LB / Δ_OOF caiu de 0.8 → 0.2. Multi-seed **satura entre 3 e 5 seeds** nesta arquitetura.

### 4.7 Camada 6 — Heteroscedastic Powell (V18 — A Inovação Campeã)

Em vez de buscar um único triplet de shifts `(s_G, s_Q, s_S)` aplicado a `log(p)` globalmente (Powell tradicional), particionamos o train+test em **5 bins de redshift por quantil** e otimizamos **shifts independentes em cada bin**.

```python
# Shifts encontrados (config quantile/n=5):
bin 0 (z ≤ 0.128):  [0.0, 1.369, 1.439]
bin 1 (z ≤ 0.374):  [0.0, 1.237, 1.433]
bin 2 (z ≤ 0.627):  [0.0, 0.853, 2.295]  ← reduz QSO, boosta STAR
bin 3 (z ≤ 1.020):  [0.0, 1.136, 1.453]
bin 4 (z >  1.020): [0.0, 1.253, 2.816]  ← STAR muito boostado em z alto
```

A predição final por linha é `argmax(log(p_meta) + shift[bin(z)])`.

- **Custo**: ~5 min (somente Powell, sem retreino). Cabe em 10 parâmetros sobre 577k linhas — sem risco de overfit estrutural.
- **Ganho**: OOF +0.00015, **LB +0.00019** (ratio 1.27 — único caso desta sessão em que OOF→LB ampliou em vez de encolher).
- **Por quê funciona**: o trade-off ótimo entre precisão e recall por classe **depende da região de redshift**. O Powell global pondera implicitamente pela distribuição marginal de z no train; o test tem dinâmicas locais ligeiramente diferentes que os shifts por bin capturam.

Configurações testadas e seu ΔOOF vs Powell global:

| Configuração          | ΔOOF       |
|-----------------------|------------|
| quantile n=3          | +0.00007   |
| quantile n=4          | +0.00011   |
| **quantile n=5**      | **+0.00015** ← campeão |
| physics (z<0.5/<1.5)  | +0.00008   |

A monotonicidade `n=3→4→5` foi sinal honesto de signal real. Estender para `n=8` (V18b) quebrou a monotonicidade e **regrediu na LB**, confirmando que 5 é o sweet-spot.

---

## 5. Métricas

| Métrica            | O que é                                              | Por que usamos         |
|--------------------|------------------------------------------------------|------------------------|
| **balanced_accuracy** | Média aritmética da recall por classe.            | Métrica oficial Kaggle; robusta a desbalanceio. |
| **recall por classe** | Fração das amostras da classe i corretamente preditas. | Diagnóstico — onde estão os erros. |
| **OOF bal_acc**     | Balanced accuracy nas predições out-of-fold.        | Proxy local de LB pública; única alavanca antes de submeter. |
| **LB pública**      | Score Kaggle no test set público.                   | Verdade fundamental (mas com ruído de amostragem). |

### Recall por classe — V18 vs históricos

| Modelo            | GALAXY rec | QSO rec  | STAR rec | OOF     | LB      |
|-------------------|------------|----------|----------|---------|---------|
| V5 (1 seed)       | 0.9518     | 0.9752   | 0.9700   | 0.9659  | 0.96670 |
| V13 (5 seeds)     | 0.9535     | 0.9767   | 0.9686   | 0.9663  | 0.96690 |
| **V18 (hetero)**  | **0.9542** | 0.9765   | 0.9685   | **0.96641** | **0.96709** |

V18 melhorou GALAXY recall (+0.0007 vs V13) sem custo significativo nas outras classes — exatamente o gargalo identificado no EDA.

---

## 6. Histórico de Submissões (LB ladder)

| Versão | Estratégia                                       | LB         | Δ vs V5     |
|--------|--------------------------------------------------|------------|-------------|
| **V18**  | **V13 + Powell heteroscedástico (quantile n=5)** | **0.96709** | **+0.00039** |
| V24    | V13 + XGB-approx 4ª base + hetero Powell         | 0.96699    | +0.00029    |
| V18b   | Hetero Powell n=8                                | 0.96696    | +0.00026    |
| V13    | V5 × 5 seeds                                     | 0.96690    | +0.00020    |
| V12    | V5 × 3 seeds                                     | 0.96686    | +0.00016    |
| V5     | Pipeline base (1 seed)                           | 0.96670    | —           |
| V5_aug | V5 + origin.csv concatenado                      | 0.96667    | −0.00003    |
| V8     | Sem meta-LGB (apenas blend + Powell)             | 0.96654    | −0.00016    |
| V7     | V5 + 4 features de specialist binário            | 0.96644    | −0.00026    |
| V11    | V5 + pseudo-labels de alta confiança (100k)      | 0.96620    | −0.00050    |
| V9     | Meta substituído por LogReg                      | 0.96563    | −0.00107    |

---

## 7. Abordagens Testadas — O Que Funcionou e o Que Não Funcionou

### Funcionou ✓

| Direção                                  | Veredito                                    |
|------------------------------------------|---------------------------------------------|
| Calibração isotônica antes do meta       | Componente essencial — sem ela, queda 0.0002+ |
| Locus features (distâncias a centróides) | Lift no meta layer; encoder geometricamente informado |
| Meta-modelo LGB                          | Aprende combinação não-linear; substituí-lo por LogReg → −0.001 |
| Multi-seed averaging (3–5 seeds)         | +0.0002 LB; única alavanca de variance reduction que sobreviveu à LB |
| Powell global de shifts de log-prob      | Recalibra o trade-off de classes; baseline obrigatório |
| **Heteroscedastic Powell (V18)**         | **+0.00019 LB sobre V13** — campeão |

### Não funcionou ✗

| Direção                                          | Por que falhou |
|--------------------------------------------------|----------------|
| Sklearn MLP como 4ª base                         | Solo 0.954, peso=0 no blend |
| Optuna re-tuning de hiperparâmetros              | Já estavam quase ótimos; −0.0002 |
| Pseudo-labeling com threshold 0.97               | Adiciona rows triviais; reforça vieses |
| Augmentação com `origin.csv` (V5_aug)            | Origin não tem `spectral_type`/`galaxy_population` — dilui sinal |
| LogReg meta (V9)                                 | Não captura não-linearidades; −0.001 |
| Specialists binários como features no meta (V7)  | Overfit no meta; −0.00026 LB |
| FT-Transformer 4ª base (V15)                     | Solo 0.944 (~1.3% abaixo dos GBTs); meta absorve |
| TabPFN como 4ª base                              | Inviável a esta escala em M3 Pro |
| LGB-DART como variante                           | 25× mais lento que GBDT; solo pior |
| LGB-GOSS como 4ª base                            | Corr 0.999 com LGB default; meta absorve |
| LGB-bagged como 4ª base                          | Mesma família, mesma absorção |
| XGB-approx como 4ª base (V23/V24)                | OOF +0.00018, **LB −0.00010** (overfit no OOF) |
| Pseudo-label de rows-fronteira (V14a)            | 5/5 seeds concordavam → rows já fáceis |
| Test-density kNN como features (V19a)            | GBT já particiona espaço; ruído puro |
| Snapshot ensembling em LGB (V16a)                | Snapshots iniciais sub-treinados; arrasta a média |
| G-vs-S specialist override em fronteira (V17a)   | Distribuição do subset enviesa o specialist |
| Hetero Powell n≥6 (V18b)                         | Curva OOF não-monotônica = overfit; LB −0.00013 |

### Lição central

Numa pipeline saturada como esta, **adicionar sinal novo no meta layer é estatisticamente perigoso**: 3 experimentos (V18b, V24, V23) tiveram OOF positivo mas LB negativo. **Apenas recalibração pós-hoc (V18) e variance reduction pura (V12/V13) sobreviveram à LB.**

Heurística: ao varrer um hiperparâmetro sobre OOF (n_bins, n_seeds, etc.), **exigir monotonicidade do começo ao fim da varredura** antes de submeter. Qualquer zigue-zague é ruído sendo capturado.

---

## 8. Como Reproduzir o Campeão

```bash
# 1. Ativar venv
source venv024/bin/activate

# 2. (Re-)gerar OOF cacheado das 5 seeds — ~57 min em M3 Pro
python experimentos/experiment_v13_5seeds.py

# 3. Heteroscedastic Powell — ~5 min, sem retreino
python champion/experiment_v18_hetero_powell.py

# 4. Gerar CSV de submissão
python champion/experiment_v18_submit.py
```

Os artefatos do passo 2 (`phase13_5seeds_oof.npz`) já estão salvos em `champion/`, então passos 3–4 podem rodar diretamente sem o passo 1.

---

## 9. Estrutura do Repositório

```
024_Predicting_Stellar_Class/
├── data/                     # train.csv, test.csv, origin.csv
├── experimentos/             # 145 arquivos: experiment_v*.py/.log/.json + phase*_*.npz + .ipynb exploratórios
├── champion/                 # V18 isolado: scripts + caches + submission CSV
│   ├── experiment_v18_hetero_powell.py
│   ├── experiment_v18_submit.py
│   ├── experiment_v18.log
│   ├── experiment_v18_results.json
│   ├── phase13_5seeds_oof.npz           ← input do V18 (output do V13)
│   ├── phase18_hetero_powell.npz        ← shifts otimizados por bin
│   └── submission18_v18_hetero_powell.csv  ← submissão Kaggle
├── submission/               # demais CSVs de submissão históricos
├── img/                      # imagens da competição
├── venv024/                  # ambiente Python local
└── README.md                 # este arquivo
```

---

## 10. Glossário Técnico

| Termo                            | Definição |
|----------------------------------|-----------|
| **Balanced accuracy**            | Média aritmética da *recall* por classe. Igual à accuracy quando classes balanceadas; mais justa quando não. |
| **Base learner**                 | Modelo de primeiro nível em um stack (aqui: LGB, XGB, Cat). |
| **Calibração isotônica**         | Regressão monotônica que mapeia scores de um classificador para probabilidades reais, sem assumir forma paramétrica. |
| **CV (cross-validation)**        | Particionamento de dados para estimar performance fora-da-amostra sem usar test. |
| **Early stopping**               | Parada antecipada do treino quando a métrica de validação para de melhorar (proteção contra overfit). |
| **EDA**                          | *Exploratory Data Analysis* — análise exploratória inicial dos dados. |
| **Fold**                         | Uma das partições do CV. Em 5-fold cada linha aparece em validação exatamente 1 vez. |
| **GBT (Gradient Boosted Trees)** | Família de modelos onde árvores são adicionadas sequencialmente para corrigir erros das anteriores (LGB, XGB, CatBoost). |
| **Heteroscedasticidade**         | Variância da resposta dependente da entrada. Aqui: o trade-off ótimo entre classes varia por bin de redshift. |
| **Hetero Powell**                | Aplicação do otimizador Powell separadamente em sub-regiões dos dados (bins de z). |
| **Hyperparameter**               | Parâmetro de configuração do modelo que não é aprendido (lr, n_estimators, depth...). |
| **Isotonic regression**          | Regressão sob restrição de monotonicidade. Usada para calibração. |
| **LB (leaderboard) pública**     | Ranking público do Kaggle, calculado sobre fração do test set. |
| **LB privada**                   | Calculada sobre a fração restante; só revelada ao final. |
| **Locus**                        | No contexto astronômico: a região no espaço de cores onde objetos de uma classe se concentram. Aqui: distância ao centróide da classe em (u-g, g-r, r-i, i-z, log z). |
| **log-prob**                     | Logaritmo de probabilidade. Trabalhar em log evita underflow e facilita shifts aditivos como recalibração. |
| **Meta-model (stacking)**        | Modelo de segundo nível que aprende a combinar predições dos base learners. |
| **NaN-native**                   | Capacidade de árvores GBT de tratar valores faltantes diretamente como ramo da árvore, sem imputação. |
| **OOF (out-of-fold)**            | Predição feita para cada linha **pelo fold em que ela foi validação**. Permite usar todo o train para treinar o próximo nível sem leak. |
| **Overfit no OOF**               | Quando uma decisão (escolher hiperparâmetro, adicionar feature) melhora OOF mas não LB — o "ganho" era ruído do split de CV. |
| **Photometric filter**           | Filtro óptico que mede brilho em uma faixa de comprimento de onda (u/g/r/i/z = UV/verde/vermelho/IV próximo/IV). |
| **Pipeline**                     | Sequência ordenada de transformações + modelos. Aqui: features → 3 GBT → calibração → meta → Powell. |
| **Powell**                       | Algoritmo de otimização derivativa-free (scipy.optimize.minimize, method='Powell'). Usado para achar shifts ótimos. |
| **Pseudo-labeling**              | Adicionar predições do modelo sobre o test como rótulos sintéticos no train. Tipicamente falha quando o modelo já está bem calibrado nas rows fáceis. |
| **QSO (Quasi-Stellar Object)**   | Quasar — núcleo galáctico ativo extremamente luminoso, frequentemente em redshift alto. |
| **Recall**                       | Fração das amostras de uma classe corretamente identificadas. |
| **Redshift (z)**                 | Desvio para o vermelho — proxy de distância cosmológica e velocidade radial. |
| **Seed**                         | Inteiro que inicializa o gerador pseudo-aleatório. Mudar a seed muda o split de folds e a inicialização dos modelos. |
| **SED (Spectral Energy Distribution)** | Distribuição de energia emitida por um objeto em função do comprimento de onda. |
| **Shift (de log-prob)**          | Constante aditiva no espaço de log-probabilidade que recalibra o prior de uma classe sem retreinar. |
| **Specialist**                   | Modelo binário treinado em um subconjunto par-a-par (ex: GALAXY vs STAR). Aqui: tentado em V7, regrediu LB. |
| **Stratified K-Fold**            | CV que preserva a proporção de classes em cada fold. |
| **TabPFN / FT-Transformer**      | Arquiteturas de deep learning para dados tabulares. Ambas testadas como 4ª base, ambas dead end nesta competição. |
| **Variance reduction**           | Reduzir variância do estimador final (ex: média de seeds). Diferente de adicionar sinal — *não* corrige viés. |

---

## 11. Citação do Dataset

fedesoriano. (January 2022). *Stellar Classification Dataset — SDSS17*. https://www.kaggle.com/fedesoriano/stellar-classification-dataset-sdss17
