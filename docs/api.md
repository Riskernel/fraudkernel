# API reference

Generated from the docstrings of the installed package. Importing `fraudkernel` needs only the core install (numpy, pandas,
pyarrow, scikit-learn); the `viz` and `ml` extras add charts and gradient boosting.

## Top level

::: fraudkernel
    options:
      members:
        - make
        - list_scenarios
        - __version__

## Simulator

::: fraudkernel.sim
    options:
      members:
        - make
        - generate
        - list_scenarios
        - SimConfig
        - LabelSpec
        - CostModel
        - labels_as_of
        - degree
        - entity_edges
        - mule_chains
        - export
        - to_csv
        - to_parquet

## Evaluation

::: fraudkernel.eval

## Policy and optimization

::: fraudkernel.policy

## Features

::: fraudkernel.features

## Entity rings and graphs

::: fraudkernel.graph

## Explainability and SAR dossiers

::: fraudkernel.explain

## Typed contracts

::: fraudkernel.schema

## Serving and agent bridge

::: fraudkernel.serve

## Adversarial stress suite

::: fraudkernel.bench.stress

## Baselines

::: fraudkernel.baselines

## Chart style

::: fraudkernel.viz
