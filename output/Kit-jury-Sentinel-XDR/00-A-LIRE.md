# Soutenance Sentinel-XDR AI

Abdellah Erraoui et Hajar MAARAF · EMSI · SC402

[Consignes, preuves et emplacements](Consignes-preuves-et-emplacements.pdf) · Sommaire cliquable et points à confirmer en page 5.

## À remettre

- [Présentation de soutenance](01-A-remettre/Sentinel-XDR-Soutenance-avec-video.pptx) — 19 diapositives, vidéo intégrée en dernière position.
- [Rapport final](01-A-remettre/Sentinel-XDR-Rapport.pdf) — 16 pages, avec les contributions du binôme.
- [Dépôt GitHub](https://github.com/Hajar-Maaraf/sentinel-xdr) — version `e25b357`. Vérifier que le jury a accès au dépôt privé. Le [ZIP du projet](01-A-remettre/Sentinel-XDR-Projet.zip) fournit une copie locale du code, des tests, des données et des modèles.

## À ouvrir avant le passage

1. Ouvrir le PowerPoint et lancer le diaporama depuis le début.
2. Ouvrir [Sentinel-XDR sur ce poste](http://localhost:18732/) et garder le [fichier de test de 422 flux](02-Demonstration/UNSW-NB15_extrait_test_jury_422.parquet) à portée de main pour l'import.
3. Garder la [vidéo MP4](02-Demonstration/Sentinel-XDR-Demonstration-7min.mp4) prête comme solution de secours. Elle dure 7 minutes et utilise l'échantillon intégré de 300 flux. Les [sous-titres SRT](02-Demonstration/Sentinel-XDR-Demonstration-7min.srt) sont fournis séparément.

Sur un autre poste, décompresser le ZIP et suivre la section Installation du README. Avec l'environnement Python installé, lancer depuis la racine décompressée.

```bash
.venv/bin/python -m streamlit run ui/app.py --server.address 127.0.0.1 --server.port 18732
```

## Déroulé de la démonstration en direct

| Temps | Ce qu’on montre |
| --- | --- |
| 0:00–1:00 | Sélectionner **Fichier**, importer le Parquet de 422 flux et cliquer sur **Analyser le fichier**. Expliquer que le jeu provient du test nettoyé et qu'il diffère de l'échantillon intégré. |
| 1:00–2:00 | Lire les compteurs. **422 flux**, **267 attaques prédites**, **157 anomalies**, **310 alertes XDR**. Parmi les anomalies, 43 sont signalées uniquement par Isolation Forest. |
| 2:00–3:30 | Dans les détails, sélectionner **XDR-000357**. La ligne d'indice 356 correspond à une attaque **Exploits**. Le modèle propose la même famille. Montrer la probabilité de cette famille (89,28 %) et le graphique SHAP. |
| 3:30–5:00 | Garder le filtre **Faible** et choisir **XDR-000179**. La ligne d'indice 178 est étiquetée **Normal**. La probabilité d'attaque (45,16 %) reste sous le seuil binaire (45,84 %). L'anomalie déclenche l'alerte. Cliquer sur **Marquer faux positif**. |
| 5:00–6:30 | Dans le **Journal d'audit**, ouvrir l'analyse de l'import et retrouver la décision de revue. Exporter les décisions en CSV. L'export contient 422 flux, dont 112 sans alerte. |
| 6:30–7:00 | Conclure sur l'intérêt de la revue humaine. Pour les métriques du projet, revenir aux résultats du test complet de 47 985 flux. |

La diapositive 18 introduit la version enregistrée de la démonstration. Pour passer en direct, basculer sur la console quand la diapositive 17 se termine.

## Répétition

La [version courte de 10 pages](03-Repetition/Sentinel-XDR-Rapport-10-pages.pdf) respecte la plage de 8 à 12 pages hors annexes indiquée dans les consignes initiales. Le ZIP contient le code du commit e25b357 et le rapport actualisé de 16 pages.

Le [guide complet du projet](03-Repetition/Sentinel-XDR_AI_Guide_complet.pdf) et les [consignes du module](03-Repetition/Projets_IA_Cybersecurite_2026_2027.pdf) servent à préparer les questions individuelles.
