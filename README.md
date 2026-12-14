# Sentinel-XDR AI

Détection et typage d'attaques réseau sur le dataset **UNSW-NB15**, avec une
console SOC (Streamlit) et une API d'inférence (FastAPI). Le projet couvre toute
la chaîne : audit des données, prétraitement, modèles supervisés et non
supervisé, calibration, explicabilité SHAP, tests, benchmark et déploiement
local.

## 1. Objectif

À partir de features tabulaires de flux réseau (34 colonnes), le système :

1. **détecte** si un flux est Normal ou attaquant (XGBoost binaire calibré) ;
2. **type** la famille d'attaque parmi 10 classes (XGBoost multi-classe
   calibré) ;
3. **signale** les comportements atypiques via Isolation Forest, utilisé comme
   signal complémentaire non supervisé ;
4. **explique** chaque alerte avec les contributions SHAP des features ;
5. expose le tout via une **API** et une **console analyste**.

Le modèle retenu est **XGBoost calibré + Isolation Forest**, servi dans la
console et l'API. Le rapport de synthèse final est dans
[`reports/s9_final_summary.md`](reports/s9_final_summary.md).

## 2. Architecture du dépôt

```text
.
├── archive/                    # UNSW-NB15 brut (train/test .parquet)
├── archive.zip                 # archive d'origine
├── data/
│   ├── processed/              # train / val / test prêts pour les modèles
│   └── demo_unseen_sample.*    # échantillon démo : 300 flux, 30 par classe
├── src/
│   ├── audit_split.py          # S2 : audit qualité + split stratifié
│   ├── preprocess.py           # S2 : encodage one-hot + standardisation
│   ├── train_baseline.py       # S3 : régression logistique
│   ├── train_ml_anomaly.py     # S4 : Random Forest, XGBoost, Isolation Forest
│   ├── train_mlp.py            # S5 : MLP PyTorch
│   ├── explain_calibrate.py    # S6 : calibration, seuil FPR, SHAP, erreurs
│   ├── inference.py            # S7 : artefacts + moteur SentinelXDR
│   ├── s8_benchmark.py         # S8 : tests automatisés + latence + FPR
│   └── build_final_summary.py  # S9 : synthèse comparative finale
├── api/main.py                 # API FastAPI : /health, /predict, /docs
├── ui/app.py                   # console Streamlit (KPI, alertes, SHAP)
├── tests/                      # pytest : moteur d'inférence + API
├── artifacts/                  # modèles sérialisés s7-v1 + metadata.json
├── reports/                    # rapports JSON/MD/CSV/PNG de chaque phase
├── requirements.txt
└── README.md
```

## 3. Choix techniques

- **Split officiel train/test** UNSW-NB15, avec une validation interne
  stratifiée (20 % du train). Le test n'est jamais utilisé pour entraîner,
  calibrer ou choisir un seuil.
- **Anti-fuite** : doublons supprimés, conflits d'étiquettes nettoyés,
  recouvrement train/test retiré ; le prétraitement (one-hot + standardisation)
  est ajusté sur le train uniquement.
- **XGBoost** : meilleur compromis supervisé (Macro-F1 binaire 0,823 brut ;
  0,814 calibré) et bien adapté aux features tabulaires hétérogènes.
- **Calibration sigmoïde** : des scores interprétables comme des probabilités
  (ECE multi-classe 0,158 → 0,037) sans dégrader le PR-AUC.
- **Seuil binaire figé à 0,4584**, choisi sur la validation avec un budget de
  10 % de faux positifs, puis conservé tel quel sur le test.
- **Isolation Forest** : apporte un signal non supervisé complémentaire
  (11 alertes uniquement anomalies sur la démo), mais n'est pas utilisé comme
  classifieur principal (FPR test 28,2 %).
- **MLP PyTorch** : comparatif académique ; compétitif mais inférieur à
  XGBoost et plus coûteux à entraîner.
- **SHAP** : explications locales/globales calculées sur le XGBoost brut ;
  les probabilités affichées restent calibrées (limite documentée).
- **Streamlit + FastAPI** : démonstration locale simple, sans dépendance
  cloud.

## 4. Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Le dépôt contient déjà `data/processed/`, `artifacts/` et `reports/` : la démo
fonctionne sans réentraînement. Pour repartir des données brutes, placer
`UNSW_NB15_training-set.parquet` et `UNSW_NB15_testing-set.parquet` dans
`archive/` (ou dézipper `archive.zip`).

## 5. Reproductibilité complète

```bash
# S2 — audit, nettoyage, split, prétraitement
python -m src.audit_split
python -m src.preprocess

# S3 — baseline régression logistique
python -m src.train_baseline

# S4 — Random Forest, XGBoost, Isolation Forest
python -m src.train_ml_anomaly

# S5 — MLP PyTorch
python -m src.train_mlp

# S6 — calibration, seuil FPR, SHAP, analyse d'erreurs
python -m src.explain_calibrate

# S7 — construction des artefacts d'inférence (s7-v1)
python -m src.inference build
python -m src.inference info

# S8 — tests pytest + latence + audit FPR
.venv/bin/python -m pytest -q
.venv/bin/python -m src.s8_benchmark

# S9 — synthèse comparative finale
.venv/bin/python -m src.build_final_summary
```

Toutes les commandes s'exécutent depuis la racine du projet ; les sorties sont
écrites dans `reports/` (JSON, Markdown, CSV, PNG) et `artifacts/`.

## 6. Lancer l'API

```bash
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Documentation interactive : <http://127.0.0.1:8000/docs>
- Santé : `curl http://127.0.0.1:8000/health`
- Prédiction sur un CSV :

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@data/demo_unseen_sample.csv" \
  -F "limit=50" \
  -F "explain=true"
```

Le champ `file` accepte CSV ou Parquet ; `limit` borne le nombre de flux et
`explain` active les explications SHAP (`max_explanations` pour les borner).

## 7. Lancer la console SOC

```bash
.venv/bin/streamlit run ui/app.py
```

Ouvrir <http://localhost:8501>. La console affiche 4 KPI (flux lus, alertes,
attaques, anomalies), une table d'alertes triée par sévérité, le détail SHAP
d'une alerte sélectionnée, les erreurs par classe et la comparaison des modèles.

## 8. Démonstration pour la soutenance (2–3 min)

1. **Lancer la console** (commande ci-dessus), puis dans la barre latérale
   garder la source « Échantillon démo » et cliquer sur
   **« Analyser l'échantillon démo »**.
2. **Commenter les KPI** : 300 flux non vus, 277 alertes XDR, 266 attaques
   détectées, 172 anomalies, latence d'analyse (~0,35 s avec SHAP).
3. **Onglet « Alertes & Explication SHAP »** : sélectionner une alerte,
   montrer la sévérité, la probabilité calibrée, la famille d'attaque prédite
   et les features qui poussent le score (SHAP).
4. **Onglet « Erreurs par Classe »** : illustrer les confusions sur les
   classes rares (Worms, Analysis) et le FPR.
5. **Onglet « Comparaison des Modèles S3–S6 »** : résumer LR → RF → XGBoost →
   MLP, la calibration et l'Isolation Forest, et rappeler que le budget FPR de
   10 % est tenu en validation mais pas sur le test (seuil non réajusté).
6. **Option API** : ouvrir <http://127.0.0.1:8000/docs> et exécuter
   `/predict` sur `data/demo_unseen_sample.csv`.

L'échantillon démo est stratifié (30 flux par classe, seed 42), n'a jamais
servi à l'entraînement ni à la calibration, et contient les étiquettes pour
montrer les erreurs. Son empreinte SHA-256 est tracée dans
`data/demo_unseen_sample_manifest.json`.

## 9. Résultats clés (test, seuils figés)

| Modèle | Cible | Macro-F1 | Recall | FPR | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Régression logistique | label | 0,717 | 93,0 % | 39,6 % | 0,666 |
| Random Forest | label | 0,793 | 95,7 % | 29,2 % | 0,932 |
| XGBoost brut | label | **0,823** | 94,1 % | 23,4 % | **0,940** |
| MLP PyTorch | label | 0,779 | 93,5 % | 30,1 % | 0,908 |
| XGBoost calibré | label | 0,814 | **95,0 %** | 25,3 % | 0,940 |
| XGBoost calibré | attack_cat | 0,526 | 60,4 % (macro) | 3,2 % (macro) | 0,567 |
| Isolation Forest | anomalie | 0,606 | 49,6 % | 28,2 % | 0,465 |

Latence du pipeline déployé (CPU, sans SHAP) : ~55 ms pour 1 000 flux ;
~10 100 flux/s par lots de 1 024 dans le benchmark S8. Détail complet :
`reports/s9_final_summary.md`.

## 10. Limites assumées

- **Dérive validation → test** : le FPR binaire passe de 9,9 % à 25,3 % ; le
  seuil est figé et n'est pas réajusté après observation du test.
- **Typage fragile** sur les classes rares (DoS, Worms) et confusions
  Fuzzers/Exploits ; le multi-classe reste un problème difficile.
- **Isolation Forest** a un FPR élevé et ne type pas les attaques : signal
  complémentaire uniquement.
- **SHAP** explique le modèle brut, pas la probabilité calibrée.
- **Périmètre** : features tabulaires déjà extraites ; l'ingestion pcap et le
  déploiement production (scalabilité, monitoring, drift) sont hors scope.
- Latences mesurées sur CPU local, hors acquisition réseau temps réel.
