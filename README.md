# WorldCup AI

Assistant RAG autour du règlement de la Coupe du monde 2026.

## Structure

Le code est organisé sous `src/` en packages dédiés à la configuration, l’ingestion, aux embeddings, à la recherche, à la génération, au pipeline RAG et à l’évaluation. Les documents sources vont dans `data/raw/`, le jeu d’évaluation dans `data/evaluation/`, et les résultats dans `results/`.

## Installation

Le projet utilise `uv` :

```sh
uv sync
cp .env.example .env
```

Renseignez les variables nécessaires à votre fournisseur de modèles dans `.env`. Ce fichier et la base Chroma persistée sont ignorés par Git.

## Utilisation

Le pipeline et les fournisseurs de modèles restent à configurer dans les modules `src/`. L’entrée de l’application est `main.py`.

## Évaluation

Le dataset de départ se trouve dans `data/evaluation/test_dataset.json`. Les résultats d’évaluation sont destinés à `results/rag_evaluation.csv`. L’interrogation et l’évaluation doivent réutiliser le pipeline défini dans `src/pipelines/rag_chain.py`.
