# idisc_vs_baselines : banc synthétique du moniteur I_disc

**Statut : note de travail exploratoire (Draft / Scope-limited).** Données synthétiques uniquement. Hors noyau figé SCCI-CORE (v1.4). Aucune revendication de supériorité de I_disc_B n'est faite. Voir `RESERVE_benchmark.md`.

## Résultats (moyenne sur 5 graines : 42, 1337, 2026, 7777, 9001)

| Méthode | AUROC | FPR@95 |
|---|---|---|
| Mahalanobis | 1,000 | 0,000 |
| Raw_JSD (non trié) | 0,9996 | 0,0007 |
| I_disc_B (profil trié) | 0,931 | 0,511 |
| Kalman_Innov | 0,872 | 0,722 |
| Entropy | 0,584 | 1,000 |
| Energy | 0,570 | 1,000 |

I_disc_B est significativement meilleur qu'Entropy, Energy et Kalman, et significativement moins bon que Raw_JSD et Mahalanobis. Le profil B est trié (il ignore l'ordre des tokens) ; le jeu synthétique a une base d'ordre fixe, ce qui avantage les méthodes sensibles à l'ordre.

## D3 (délai d'alerte face à l'entropie) : exploratoire

Seuils au 95e centile des scores ID de calibration. Taux de détection plus précoce : 0,49 ; 0,60 ; 0,57 ; 0,64 ; 0,68 (moyenne 0,596). Ce protocole a été révisé après observation des résultats (la première version, à seuils Clopper-Pearson, donnait 0 % de détection précoce) ; il n'est donc pas confirmatoire. Raw_JSD et Mahalanobis ne sont pas évalués sur D3.

## D4 (indices permutés) : exploratoire, python_mirror

Ajout en v0.1.1 : `scripts/run_d4_permuted.py` compare les scores sous ordre fixe et sous permutation aléatoire des indices du vocabulaire (miroir Python, sans binaire C, sans seuils Clopper-Pearson). Résultats dans `reports/d4_permuted.csv`, non comparables à `reports/summary.csv`. Conçu après lecture des résultats v0.1.0 (voir RESERVE_benchmark.md, section 7).

| Méthode | AUROC fixed | AUROC permuted |
|---|---|---|
| Mahalanobis | 1,0000 | 0,9868 |
| Raw_JSD | 0,9994 | 0,4356 (score inversé) |
| I_disc_B (miroir) | 0,9484 | 0,9484 |
| Entropy | 0,5701 | 0,5701 |
| Energy | 0,5597 | 0,5597 |

Les scores triés sont invariants par construction ; Mahalanobis ne s'effondre pas. Aucune preuve Frama-C/WP n'est fournie dans cette version.

## Limites

- Calibration Clopper-Pearson : sélection in-sample sur 100 quantiles, non corrigée de la multiplicité.
- Latence : `scci_lock_step` seul, hors extraction de logits ; `reports/summary.csv` n'est pas reproductible à l'octet près.

## Contenu et intégrité

`scci_monitor_gate.h`, `src/`, `scripts/run_benchmark.py`, `reports/summary.csv`, `RESERVE_benchmark.md`. Vérification : `sha256sum -c manifest.sha256`.

SHA-256 de l'archive `scci-idisc-vs-baselines-bench-idisc-v0.1.0.zip` : ca43c257ccd2f93d366a2099bdc8a06b9525ecb608a7da1cacadc5cf3c3da174.

Tag Git : `bench-idisc-v0.1.0`, commit `e372368`.

## Archive

Version 0.1.0 : https://doi.org/10.5281/zenodo.25700903 (DOI toutes versions : https://doi.org/10.5281/zenodo.25700902).

Version 0.1.1 : https://doi.org/10.5281/zenodo.25702614 (tag Git bench-idisc-v0.1.1, commit d621a29). SHA-256 de l'archive scci-idisc-vs-baselines-bench-idisc-v0.1.1.zip : ab0ff61079c1792ed8c164e147e0ab90a44a500e9b2ae3857e622d88d9bfed81. Le DOI toutes versions reste https://doi.org/10.5281/zenodo.25700902.

## Licence

MIT (voir `LICENSE`). Citation : voir `CITATION.cff`.
