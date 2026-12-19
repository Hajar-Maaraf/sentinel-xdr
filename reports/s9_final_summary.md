# Sentinel-XDR AI — Synthèse finale S9

Généré le 2026-12-19T15:41:44.564266+00:00.

## 1. Verdict

Le pipeline retenu est **XGBoost calibré + Isolation Forest**, servi par une
API FastAPI et une console Streamlit. XGBoost est le meilleur compromis
supervisé sur le test ; la calibration et le seuil figé privilégient le rappel
au prix d'un FPR test élevé. Isolation Forest apporte un signal complémentaire
non supervisé, mais ne doit pas être utilisé seul comme classifieur.

## 2. Protocole

- Dataset : UNSW-NB15, split officiel train/test, validation interne.
- 77,037 flux train, 19,259 validation,
  47,985 test.
- 34 features brutes, 186
  features après encodage one-hot et standardisation.
- Prétraitement fit sur train uniquement ; val pour sélection/calibration ;
  test évalué une seule fois avec seuils figés.
- Doublons supprimés, conflits binaires nettoyés, recouvrement train/test retiré, prétraitement fit sur train uniquement.
- Cibles : `label` (Normal/Attack) et `attack_cat` (10 classes).

## 3. Résultats binaires sur le test

| Modèle | Source | Macro-F1 | Recall attaque | FPR attaque | PR-AUC attaque | Latence e2e (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- |
| Régression logistique | S3 | 0.7174 | 93.0% | 39.6% | 0.6655 | 3.68 |
| Random Forest | S4 | 0.7925 | 95.7% | 29.2% | 0.9318 | 12.39 |
| XGBoost brut | S4 | 0.8228 | 94.1% | 23.4% | 0.9395 | 5.83 |
| MLP PyTorch | S5 | 0.7786 | 93.5% | 30.1% | 0.9078 | 7.83 |
| XGBoost calibré | S6 | 0.8143 | 95.0% | 25.3% | 0.9395 | 6.05 |

## 4. Résultats multi-classe sur le test

| Modèle | Source | Macro-F1 | Recall macro | FPR macro | PR-AUC macro | Latence e2e (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- |
| Régression logistique | S3 | 0.3215 | 53.8% | 5.2% | 0.3277 | 3.68 |
| Random Forest | S4 | 0.4645 | 61.3% | 3.9% | 0.5270 | 16.58 |
| XGBoost brut | S4 | 0.5096 | 66.2% | 3.7% | 0.5615 | 28.92 |
| MLP PyTorch | S5 | 0.3728 | 59.5% | 4.4% | 0.4079 | 8.41 |
| XGBoost calibré | S6 | 0.5261 | 60.4% | 3.2% | 0.5669 | 25.37 |

Note : le FPR et le PR-AUC multi-classe sont des moyennes macro. Le hasard
d'un classifieur multi-classe est nettement plus difficile à battre que pour
le binaire.

## 5. Détection d'anomalies sur le test

| Modèle | Source | Macro-F1 | Recall attaque | FPR attaque | PR-AUC attaque | Latence e2e (ms/1k) |
| --- | --- | --- | --- | --- | --- | --- |
| Isolation Forest | S4 | 0.6062 | 49.6% | 28.2% | 0.4648 | 24.19 |

## 6. Recall par classe

### Binaire / anomalie

| Modèle | Recall Normal | Recall Attack |
| --- | --- | --- |
| Régression logistique | 60.4% | 93.0% |
| Random Forest | 70.8% | 95.7% |
| XGBoost brut | 76.6% | 94.1% |
| MLP PyTorch | 69.9% | 93.5% |
| Isolation Forest | 71.8% | 49.6% |
| XGBoost calibré | 74.7% | 95.0% |

### Multi-classe

| Modèle | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Normal | Reconnaissance | Shellcode | Worms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Régression logistique | 60.0% | 22.8% | 5.1% | 40.6% | 63.7% | 50.5% | 54.1% | 82.4% | 85.4% | 73.2% |
| Random Forest | 48.4% | 46.1% | 26.9% | 74.7% | 81.2% | 58.8% | 59.8% | 87.7% | 90.5% | 39.0% |
| XGBoost brut | 43.2% | 51.3% | 42.1% | 71.2% | 83.7% | 70.3% | 62.5% | 86.8% | 92.2% | 58.5% |
| MLP PyTorch | 42.8% | 46.8% | 26.7% | 50.4% | 70.7% | 50.0% | 59.6% | 87.2% | 80.7% | 80.5% |
| XGBoost calibré | 32.4% | 61.0% | 22.3% | 84.8% | 69.8% | 61.3% | 75.2% | 82.5% | 70.8% | 43.9% |

| Support test | Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Normal | Reconnaissance | Shellcode | Worms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Flux | 250 | 267 | 1,380 | 7,280 | 4,225 | 1,234 | 31,095 | 1,918 | 295 | 41 |

## 7. Calibration et seuil

- Seuil binaire S6 : **0.4584**, choisi sur la
  moitié validation dédiée, avec budget FPR 10 %.
- La calibration sigmoïde améliore nettement l'ECE multi-classe (0.1575 → 0.0372) mais ne change pas le classement PR-AUC.
- Le budget FPR est respecté en validation mais **dépassé sur le test** : le
  seuil n'est pas réajusté après observation du test.

| Détecteur | Seuil | Recall val | Recall test | FPR val | FPR test | Écart FPR |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost calibré | 0.4584 | 95.5% | 95.0% | 9.9% | 25.3% | +0.1536 |
| Isolation Forest | -0.0786 | 57.8% | 49.6% | 25.5% | 28.2% | +0.0279 |

## 8. Latence et explicabilité

Latence du pipeline S8 (médiane, test, sans SHAP) :

| Lot de flux | Bout-en-bout (ms) | Débit (flux/s) | SHAP binaire (ms) |
| --- | --- | --- | --- |
| 1 | 49.47 | 20 | 2.54 |
| 16 | 51.13 | 313 | 7.30 |
| 64 | 62.09 | 1,031 | 48.22 |
| 256 | 73.95 | 3,462 | 109.84 |
| 1,024 | 101.36 | 10,103 | 311.92 |

Le SHAP local est calculé sur le XGBoost brut ; les probabilités affichées
sont calibrées. Les explications sont donc des contributions au score brut,
pas une décomposition exacte de la probabilité calibrée.

## 9. Limites

- Décalage de distribution validation → test : le FPR binaire passe de 9,94 % à 25,31 %, au-delà du budget de 10 %.
- Le seuil S6 est figé ; aucun réajustement n'est effectué après observation du test.
- Le typage multi-classe reste fragile, surtout sur les classes rares (DoS, Worms) et les confusions Fuzzers/Exploits.
- Isolation Forest a un FPR élevé et ne type pas les attaques ; il est utilisé comme signal complémentaire.
- Le MLP est compétitif mais inférieur à XGBoost et plus coûteux à entraîner.
- Les latences sont mesurées sur CPU, hors acquisition réseau temps réel et hors SHAP.
- Les contributions SHAP portent sur le modèle brut, pas sur la probabilité calibrée.
- Le projet travaille sur des features tabulaires extraites ; l'ingestion pcap et le déploiement production restent hors scope.

## 10. Recommandations

- Retenir XGBoost calibré pour la détection et le typage, avec Isolation Forest en signal d'anomalie complémentaire.
- Utiliser le seuil S6 en exploitation et surveiller le FPR réel avant tout passage en production.
- Rappeler que le budget FPR de 10 % est une cible de validation : sur le test il n'est pas tenu.
- Améliorer les classes rares par augmentation de données, pondération ou seuils par classe.
- Prévoir une recalibration périodique et un suivi de dérive de distribution.
- Conserver les explications SHAP pour la revue analyste, avec validation humaine des alertes.

## 11. Utilisation de la console

```bash
.venv/bin/streamlit run ui/app.py
```

Puis cliquer sur **Analyser l'échantillon d'exemple**.
L'échantillon contient 300 flux non utilisés à
l'entraînement (30 par classe), avec étiquettes
pour visualiser les erreurs par classe. Voir le README pour le mode d'emploi.

---

Rapports sources : `reports/s3_*`, `s4_*`, `s5_*`, `s6_*`, `s8_*`.
Synthèse machine : `reports/s9_final_summary.json`.
