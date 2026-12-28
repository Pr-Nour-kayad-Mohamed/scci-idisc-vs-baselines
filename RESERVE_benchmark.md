# RESERVE_benchmark.md — Limites, non-confusions et intégrité

**Composant :** `benchmarks/idisc_vs_baselines/` (SCCI-CORE Monitor Gate, compagnon)
**Auteur :** Mohamed Nour Kayad (ORCID 0009-0002-1443-7599)
**Plateforme de mesure :** Termux ARM64, binaire C compilé avec `-Wall -Wextra -Werror`.

## 1. Règles de non-confusion
* Aucun héritage des Passes 7-12 : leurs preuves ne couvrent pas `scci_monitor_eval` ni ces scripts.
* Données entièrement synthétiques (générées par `generate_dataset`). Aucune conclusion sur des logits de LLM réels.
* Fixtures D1 : 7 cas de test, 9 lignes émises. Résultat identique à 12 décimales entre x86-64 et ARM64.
* `reports/summary.json` (horodaté) et `reports/run_history.jsonl` sont des journaux non scellés.

## 2. Résultats (5 graines : 42, 1337, 2026, 7777, 9001)
| Méthode | AUROC moyenne | FPR@95 moyen |
|---|---|---|
| Mahalanobis | 1,000 | 0,000 |
| Raw_JSD (non trié) | 0,9996 | 0,0007 |
| I_disc_B (profil trié, C) | 0,931 | 0,511 |
| Kalman_Innov | 0,872 | 0,722 |
| Entropy | 0,584 | 1,000 |
| Energy | 0,570 | 1,000 |

* I_disc_B est significativement meilleur qu'Entropy, Energy et Kalman, et significativement moins bon que Raw_JSD et Mahalanobis.
* Le profil B est trié (il ignore l'ordre des tokens) ; le jeu synthétique a une base d'ordre fixe, ce qui avantage les méthodes sensibles à l'ordre.
* Aucune revendication de supériorité de I_disc_B n'est faite.

## 3. D3 (délai d'alerte face à l'entropie)
* Seuils fixés au 95e centile des scores ID de calibration (5 % de fausses alarmes par échantillon, pour chaque méthode).
* Détection plus précoce que l'entropie : 0,49 ; 0,60 ; 0,57 ; 0,64 ; 0,68 (moyenne 0,596). Délai médian : 0,0 ; 1,5 ; 2,0 ; 4,0 ; 3,0 pas.
* Limites : pas de début de dérive défini ; fausses alarmes par trajectoire non contrôlées ; Raw_JSD et Mahalanobis non évalués.
* L'ancienne version de D3 (seuils CP) est invalidée : le seuil d'entropie rejetait 100 % des exemples ID, d'où 0 % de détection précoce.

## 4. Autres limites
* Calibration Clopper-Pearson : sélection in-sample sur 100 quantiles, non corrigée de la multiplicité ; seuils très bas, abstention ID élevée (voir `id_abstain_rate` dans `summary.csv`).
* Latence : mesure de `scci_lock_step` seul, hors extraction de logits ; p50 1,5 us environ, résolution du minuteur limitée.
* `summary.csv` contient des colonnes de latence mesurées à chaque exécution : son empreinte n'est pas reproductible à l'identique.

## 5. Manifeste
`manifest.sha256` couvre `scci_monitor_gate.h`, `src/scci_monitor_gate.c`, `src/bench_runner.c`, `scripts/run_benchmark.py` et `reports/summary.csv` (instantané).

## 6. Révision post hoc de D3
Le protocole D3 a été modifié après observation des résultats : la première version (seuils Clopper-Pearson) donnait 0 % de détection précoce parce que le seuil d'entropie rejetait 100 % des exemples ID. Les seuils ont ensuite été fixés au 95e centile des scores ID de calibration. Ce choix n'a pas été pré-enregistré ; les résultats D3 sont donc exploratoires et non confirmatoires.

## 7. D4 : régime à indices permutés (python_mirror, post hoc)

- D4 a été conçu après lecture des résultats de v0.1.0, à titre exploratoire et non confirmatoire.
- Les valeurs de `reports/d4_permuted.csv` proviennent d'un miroir Python (source=python_mirror) : aucun binaire C n'a été exécuté, aucun seuil Clopper-Pearson n'est appliqué. Elles ne sont pas comparables aux valeurs de `reports/summary.csv` (v0.1.0).
- Résultats moyens sur 5 graines (AUROC fixed → permuted) : Mahalanobis 1,0000 → 0,9868 ; Raw_JSD 0,9994 → 0,4356 (score inversé) ; I_disc_B miroir 0,9484 → 0,9484 ; Entropy 0,5701 → 0,5701 ; Energy 0,5597 → 0,5597.
- Mahalanobis ne s'effondre pas sous permutation : la somme des logits reste invariante et informative.
- L'invariance du miroir I_disc_B est exacte par construction (permutation tirée avec un générateur séparé) ; elle ne démontre rien sur des logits de LLM réels.
- Les contrats ACSL ne figurent pas dans cette version ; aucune preuve Frama-C/WP n'a été exécutée.
