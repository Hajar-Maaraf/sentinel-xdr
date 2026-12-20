# Démonstration pour la soutenance (7 minutes)

Lancer Streamlit en local. Garder la limite à 1 000 alertes pour voir aussi
les anomalies de faible sévérité. Les repères ci-dessous concernent les modèles
s7-v1 et le Parquet intégré, dans son ordre d’origine.

| Temps | Manipulation et commentaire |
|---|---|
| 0:00–0:45 | Présenter le but du tri des flux et les deux détecteurs. Montrer le [manifeste](data/sample_flows_manifest.json). |
| 0:45–1:30 | Choisir « Échantillon d'exemple » et lancer l’analyse. Les 300 flux viennent du test, 30 par classe. Les cibles sont exclues de l’inférence. |
| 1:30–2:15 | Lire les compteurs. Les 266 prédictions positives et les 172 anomalies se recoupent sur 161 flux. On obtient 277 alertes. |
| 2:15–3:30 | Sélectionner XDR-000087, ligne 86 du CSV hors en-tête en comptant depuis zéro. La classe réelle et la famille proposée sont Exploits. Montrer ackdat (+3,20) et tcprtt (+1,48) sur le score brut XGBoost. |
| 3:30–4:30 | Filtrer la sévérité Faible. XDR-000119 est normal dans le fichier. Sa probabilité binaire de 43,31 % reste sous le seuil, mais son score −0,0336 dépasse −0,0786. Vérifier la ligne 118, puis cliquer sur « Marquer faux positif ». |
| 4:30–5:30 | Rétablir les filtres. Distinguer les erreurs binaires et le bilan combiné. Sur la démo, 14 des 30 flux normaux déclenchent une alerte. Comparer au test complet ci-dessous. |
| 5:30–6:30 | Ouvrir le journal, retrouver l’identifiant de l’analyse et vérifier les lignes 86 et 118. Retrouver ensuite la décision humaine dans les événements JSONL. Montrer les seuils et l’empreinte du lot. |
| 6:30–7:00 | Exporter les décisions CSV. Conclure sur le coût des anomalies seules et la nécessité d’une revue humaine. |

## Répétition à deux

Avant le passage, ouvrir la console et le [bilan du test](reports/alert_metrics.json).
Préparer aussi le [CSV](data/sample_flows.csv) pour vérifier les étiquettes.
Le dépôt GitHub est privé. Vérifier l’accès du jury avant de compter sur le lien.

**Répartition proposée pour le premier essai.** Abdellah présente les données
et l’alerte critique jusqu’à 3 min 30. Il passe la parole à Hajar avec la question
« Que fait la console quand seul le détecteur d’anomalies se déclenche ? »
Hajar montre le faux positif, le journal et la conclusion. Refaire l’essai en
échangeant les rôles, car les questions sont individuelles.

**Bilan du test complet.** Sur 47 985 flux, le rappel passe de 95,02 % à
96,09 % avec la règle combinée. Le taux de faux positifs passe de 25,31 % à
44,26 %. Les 6 075 alertes supplémentaires comprennent 180 vraies attaques
et 5 895 faux positifs, soit environ 33 fausses alertes par attaque supplémentaire.

## Questions individuelles

**Quelles données le modèle a-t-il déjà vues ?** L’entraînement comprend
77 037 flux. Les 19 259 flux de validation servent aux réglages. Les 300
exemples proviennent du test. Les contrôles comparent leurs variables
explicatives aux deux autres partitions et vérifient l’empreinte du fichier.

**Pourquoi la précision paraît-elle meilleure pendant la démonstration ?**
Les attaques représentent 270 des 300 exemples, contre 16 890 des 47 985
flux de test. Sur la démonstration, 263 des 277 alertes sont justifiées.
La prévalence des attaques change la précision observée.

**Pourquoi choisir XGBoost ?** Son macro-F1 binaire brut de 0,8228 dépasse
celui de la régression logistique (0,7174). La calibration et le seuil choisi
favorisent le rappel, avec un macro-F1 de 0,8143.

**Pourquoi la cible de 10 % est-elle dépassée ?** Elle concerne les flux
normaux de la moitié de validation dédiée au seuil binaire. Les performances
varient sur le test. Identifier les causes exactes exige une analyse des
distributions. Modifier le seuil sur le test rendrait la comparaison biaisée.

**Pourquoi une attaque peut-elle être mal nommée ?** Le détecteur binaire
décide si le flux paraît malveillant. Le classifieur multiclasse tente de
reconnaître sa famille. Dans l’expérience S6, il confond 676 des 1 380 DoS
avec Exploits. La catégorie reste une hypothèse.

**Que signifie une contribution SHAP positive ?** Elle augmente le score
brut de XGBoost. Elle n’indique ni un pourcentage ni la cause d’une
attaque. Elle ne décrit pas la décision d’Isolation Forest.

**Comment retrouver une décision après plusieurs imports ?** L’identifiant
de l’analyse et l’indice de ligne désignent le flux. Le fichier JSONL trace
la revue humaine et SQLite conserve les décisions du modèle. L’identifiant
XDR seul recommence à chaque lot.

**Pourquoi le nom XDR ?** Le projet reprend le tri des alertes d’une console
SOC. Son périmètre actuel couvre des flux réseau tabulaires. Une extension
pourrait corréler ces observations avec les événements des postes et des identités.

## Vérification avant le passage

Depuis la racine, après l’[installation](README.md#5-installation), lancer
les tests et démarrer la console dans un environnement de répétition isolé.

```bash
.venv/bin/python -m pytest -q
export SENTINEL_AUDIT_LOG="$PWD/logs/repetition.jsonl"
export SENTINEL_AUDIT_DB="$PWD/var/repetition.sqlite3"
.venv/bin/python -m streamlit run ui/app.py --server.address 127.0.0.1
```

Si l’interface est indisponible, ouvrir un deuxième terminal à la racine et
lancer `.venv/bin/python -m uvicorn api.main:app --host 127.0.0.1`.
Utiliser l’[exemple de requête CSV](README.md#7-lancer-lapi) avec
`limit=300` pour inclure les alertes faibles. L’API renvoie les décisions
du modèle. La revue manuelle se fait dans la console.
