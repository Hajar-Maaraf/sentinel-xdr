# Sentinel-XDR AI

**Détection et classification d’attaques réseau sur UNSW-NB15**

Projet SC402 · EMSI · 2026–2027

Abdellah Erraoui et Hajar MAARAF · Binôme 4

Sentinel-XDR AI aide l’analyste à examiner les flux réseau suspects. La
console Streamlit et l’API FastAPI partagent le même moteur de prédiction.
Le moteur associe XGBoost calibré à Isolation Forest, explique les scores
XGBoost avec SHAP et trace les décisions dans un journal d’audit.

## Accès rapide

| Ressource | Contenu |
| --- | --- |
| [Rapport final](output/pdf/Sentinel-XDR-Rapport.pdf) | Données, méthode, résultats et limites |
| [Présentation](output/Kit-jury-Sentinel-XDR/01-A-remettre/Sentinel-XDR-Soutenance-avec-video.pptx) | PowerPoint avec la vidéo intégrée |
| [Vidéo de démonstration](output/Kit-jury-Sentinel-XDR/02-Demonstration/Sentinel-XDR-Demonstration-7min.mp4) | Analyse commentée de 7 minutes |
| [Kit de soutenance](output/Kit-jury-Sentinel-XDR/00-A-LIRE.md) | Livrables, déroulé de la démonstration et extrait de test de 422 flux |
| [Installation](#5-installation) | Préparer l’environnement, lancer les tests et démarrer la console |

Sur les **47 985 flux du jeu de test**, XGBoost calibré détecte **95,02 % des
attaques**, avec une précision de **67,10 %** et un taux de faux positifs de
**25,31 %**. La [section Résultats](#9-résultats-clés-test-seuils-figés)
compare ces mesures à celles de la règle combinant XGBoost et Isolation Forest.

## 1. Objectif

À partir de features tabulaires de flux réseau (34 colonnes), le système :

1. **détecte** si un flux est Normal ou attaquant (XGBoost binaire calibré) ;
2. **type** la famille d'attaque parmi 10 classes (XGBoost multi-classe
   calibré) ;
3. **signale** les comportements atypiques via Isolation Forest, utilisé comme
   signal complémentaire non supervisé ;
4. **explique** les scores bruts de XGBoost avec SHAP ;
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
│   └── sample_flows.*          # échantillon d'exemple : 300 flux, 30 par classe
├── src/
│   ├── audit_split.py          # S2 : audit qualité + split stratifié
│   ├── preprocess.py           # S2 : encodage one-hot + standardisation
│   ├── train_baseline.py       # S3 : régression logistique
│   ├── train_ml_anomaly.py     # S4 : Random Forest, XGBoost, Isolation Forest
│   ├── train_mlp.py            # S5 : MLP PyTorch
│   ├── explain_calibrate.py    # S6 : calibration, seuil FPR, SHAP, erreurs
│   ├── inference.py            # S7 : artefacts + moteur SentinelXDR
│   ├── decisions.py            # décisions par flux dans SQLite
│   ├── evaluate_alerts.py      # comparaison binaire et alertes combinées
│   ├── audit.py                # S8 : journal d'audit JSONL
│   ├── s8_benchmark.py         # S8 : tests automatisés + latence + FPR
│   └── build_final_summary.py  # S9 : synthèse comparative finale
├── api/main.py                 # API FastAPI : /health, /predict, /audit, /docs
├── ui/app.py                   # console Streamlit (KPI, alertes, SHAP, audit)
├── tests/                      # pytest : moteur d'inférence, API, audit
├── artifacts/                  # modèles sérialisés s7-v1 + metadata.json
├── reports/                    # rapports JSON/MD/CSV/PNG de chaque phase
├── logs/                       # journal d'audit JSONL généré à l'exécution
├── requirements.txt
└── README.md
```

## 3. Données

### 3.1 Source et licence

- **Jeu de données** : UNSW-NB15 (UNSW Canberra, Australian Centre for Cyber
  Security), créé par Nour Moustafa et Jill Slay (2015).
- **Source officielle** : <https://research.unsw.edu.au/projects/unsw-nb15-dataset>
- **Fichiers utilisés** : `archive/UNSW_NB15_training-set.parquet` (175 341
  flux) et `archive/UNSW_NB15_testing-set.parquet` (82 332 flux), version
  Parquet à 34 variables, sans script de conversion initiale des CSV (également dans `archive.zip`).
- **Licence / conditions** : usage libre pour la recherche académique accordé
  en perpétuité ; usage commercial interdit sans accord des auteurs ; citation
  des auteurs obligatoire. Projet strictement académique de laboratoire, sans
  collecte réseau réelle ni cible tierce.
- **Citation** : N. Moustafa et J. Slay, « UNSW-NB15: a comprehensive data set
  for network intrusion detection systems (UNSW-NB15 network data set) »,
  *Military Communications and Information Systems Conference (MilCIS)*, IEEE,
  2015.
- N. Moustafa et J. Slay (2016), *The evaluation of Network Anomaly Detection
  Systems: Statistical analysis of the UNSW-NB15 dataset and the comparison
  with the KDD99 dataset*, Information Security Journal.

### 3.2 Schéma des données

Chaque ligne représente un flux réseau agrégé. Les fichiers bruts contiennent
36 colonnes : 34 features, la cible multi-classe `attack_cat` et la cible
binaire `label` (`0` = Normal, `1` = Attack). Aucune colonne `id` n'est
conservée.

| Groupe | Colonnes |
| --- | --- |
| Protocole / service | `proto` (catégorielle, 133 modalités), `service` (13), `state` (9) |
| Volume et débit | `spkts`, `dpkts`, `sbytes`, `dbytes`, `rate`, `sload`, `dload` |
| Durée, pertes, temporisation TCP | `dur`, `sloss`, `dloss`, `sinpkt`, `dinpkt`, `sjit`, `djit`, `swin`, `stcpb`, `dtcpb`, `dwin`, `tcprtt`, `synack`, `ackdat` |
| Contenu / profondeur | `smean`, `dmean`, `trans_depth`, `response_body_len` |
| Connexions et protocoles applicatifs | `ct_src_dport_ltm`, `ct_dst_sport_ltm`, `is_ftp_login`, `ct_ftp_cmd`, `ct_flw_http_mthd`, `is_sm_ips_ports` |

- **Cible binaire `label`** : `0` Normal / `1` Attack.
- **Cible multi-classe `attack_cat`** (10 classes) : Normal, Generic, Exploits,
  Fuzzers, DoS, Reconnaissance, Analysis, Backdoor, Shellcode, Worms.
- **Déséquilibre** : dans le train nettoyé, Exploits = 15 485 flux contre 99
  Worms (et 7 280 contre 41 dans le test) ; d'où le suivi du Macro-F1 et du
  recall par classe.
- **Types** : numériques (`int8` à `int64`, `float32`) et catégorielles
  (`proto`, `service`, `state`, `attack_cat`), sans valeur manquante ni infinie.

### 3.3 Nettoyage et partition train / validation / test

Le split officiel train/test est respecté. Le test n'est jamais utilisé pour
entraîner, calibrer ou choisir un seuil.

| Étape | Train | Test |
| --- | --- | --- |
| Fichier officiel | 175 341 | 82 332 |
| Doublons exacts supprimés | −78 519 | −32 361 |
| Conflits d'étiquettes binaires retirés | −526 | 0 |
| Recouvrement train/test retiré | — | −1 986 |
| Flux retenus | 96 296 | 47 985 |
| Split interne | train 77 037 / val 19 259 (`StratifiedGroupKFold`, 20 %) | test 47 985 |

- Les doublons sont supprimés pour éviter toute fuite train/test et la
  surpondération de flux identiques.
- Un conflit binaire correspond à des features identiques avec `label` 0 et 1 ;
  ces lignes ambiguës sont retirées du train.
- Le recouvrement exact entre train et test est retiré du test.
- Le split interne utilise `StratifiedGroupKFold` sur les features
  (`random_state=42`) : un groupe = une signature de features, il ne peut pas
  être réparti entre train et validation.
- Le prétraitement (one-hot + standardisation) est ajusté sur le train
  uniquement, puis appliqué à validation et test.

### 3.4 Scripts de préparation

```bash
python -m src.audit_split   # audit qualité, nettoyage, split -> data/processed/ + reports/audit_report.json
python -m src.preprocess    # one-hot + standardisation fit train -> data/processed/ (X préparés)
```

L'échantillon d'exemple `data/sample_flows.{parquet,csv}` (300 flux, 30 par
classe, seed 42) est tiré du test tenu à l'écart de l'entraînement ; son
empreinte SHA-256 et sa provenance sont dans `data/sample_flows_manifest.json`.
Il n'a jamais servi à l'entraînement ni à la calibration.

## 4. Choix techniques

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
  (11 alertes uniquement anomalies sur l'échantillon d'exemple), mais n'est pas utilisé comme
  classifieur principal (FPR test 28,2 %).
- **MLP PyTorch** : comparatif académique ; compétitif mais inférieur à
  XGBoost et plus coûteux à entraîner.
- **SHAP** : explications locales/globales calculées sur le XGBoost brut ;
  les probabilités affichées restent calibrées (limite documentée).
- **Streamlit + FastAPI** : interface locale simple, sans dépendance cloud.

## 5. Installation

```bash
# Démonstration sur Linux x86-64 avec Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m pytest -q
python -m streamlit run ui/app.py --server.address 127.0.0.1
```

Si vous utilisez uv, les commandes équivalentes sont
`uv venv --python 3.12 .venv` et `uv pip install -r requirements-demo.txt`.
Lancer ensuite les commandes de test et de démarrage avec `.venv/bin/python`.
Le profil de démonstration utilise XGBoost CPU et ne nécessite pas PyTorch.
Pour réentraîner tous les modèles (section 6), installer `requirements.txt`
dans un environnement séparé.

Le dépôt contient déjà `data/processed/`, `artifacts/` et `reports/` :
l'inférence fonctionne sans réentraînement. Pour repartir des données brutes, placer
`UNSW_NB15_training-set.parquet` et `UNSW_NB15_testing-set.parquet` dans
`archive/` (ou dézipper `archive.zip`).

## 6. Reproductibilité complète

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

## 7. Lancer l'API

```bash
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Documentation interactive : <http://127.0.0.1:8000/docs>
- Santé : `curl http://127.0.0.1:8000/health`
- Prédiction sur un CSV :

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@data/sample_flows.csv" \
  -F "limit=50" \
  -F "explain=true"
```

Le champ `file` accepte CSV ou Parquet ; `limit` borne le nombre d’alertes renvoyées et
`explain` active les explications SHAP (`max_explanations` pour les borner).

Chaque requête et chaque prédiction sont tracées dans `logs/audit.jsonl`
(horodatage UTC, source, nombre de flux, alertes, seuils, latence, statut).
Le journal est consultable via `GET /audit?limit=50` (filtre optionnel
`event=prediction`) et téléchargeable depuis la console.

## 8. Lancer la console SOC

```bash
.venv/bin/streamlit run ui/app.py
```

Ouvrir <http://localhost:8501>. La console affiche 4 KPI (flux lus, alertes,
attaques, anomalies), une table d'alertes triée par sévérité, le détail SHAP
d'une alerte sélectionnée, les erreurs par classe, la comparaison des modèles
et un onglet **Journal d'audit**. Les boutons « Confirmer l'alerte » et
« Marquer faux positif » enregistrent la décision analyste dans
`logs/audit.jsonl`.

La source « Échantillon d'exemple » charge 300 flux de référence (30 par
classe) ; la source « Fichier » accepte un CSV ou Parquet de flux réseau.

### Décisions par flux et revue humaine

Streamlit et POST /predict partagent `var/audit.sqlite3` (variable
`SENTINEL_AUDIT_DB` pour changer le chemin). Chaque analyse réussie conserve
l’heure UTC, la source, l’empreinte du fichier ou du corps JSON, les seuils,
la version, les volumes et le temps de traitement hors écriture. Le même identifiant relie les prédictions, les analyses et les avis humains dans le fichier JSONL. L’API renvoie
`analysis_id`. Chaque ligne conserve sa décision et ses scores, sans le flux
brut. Une anomalie seule a une probabilité de catégorie nulle au sens JSON
(`null`). En cas d’échec d’écriture SQLite, l’API renvoie 503. Les 50 derniers lots
sont consultables dans la console, y compris avant toute analyse. La base ne
se purge pas automatiquement. Réserver la console aux utilisateurs locaux
autorisés, car ils partagent l’historique.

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

### Décisions combinées sur les 47 985 flux de test

| Règle | Vrais positifs | Faux positifs | Rappel | Précision | FPR |
|---|---:|---:|---:|---:|---:|
| Binaire calibré | 16 049 | 7 869 | 95,02 % | 67,10 % | 25,31 % |
| Binaire ou anomalie | 16 229 | 13 764 | 96,09 % | 54,11 % | 44,26 % |

Les 6 075 anomalies seules ajoutent 180 attaques et 5 895 faux positifs.
Lancer `.venv/bin/python -m src.evaluate_alerts` pour reproduire le
[bilan](reports/alert_metrics.json) sans ajuster les seuils. Le budget de
10 % s’applique au détecteur binaire sur la validation.

Latence historique S8 (CPU, hors SHAP et journal) de 101,36 ms par lot de 1 024 flux, soit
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

## 11. Livrables et traçabilité

- **Synthèse comparative finale** : [`reports/s9_final_summary.md`](reports/s9_final_summary.md)
- **Journal d'audit** : `logs/audit.jsonl`, exposé par `GET /audit` et l'onglet
  « Journal d'audit » de la console.
- **Échantillon d'exemple** : `data/sample_flows.csv` / `.parquet`
  (300 flux, manifeste SHA-256 associé).
- **Tests** : `.venv/bin/python -m pytest -q` (18 tests : inférence, API, audit et parcours Streamlit).
- **Données** : source, licence, schéma, partition et scripts de préparation
  détaillés en section 3.
