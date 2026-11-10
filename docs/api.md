# API reference

Generated from the docstrings of the installed package. Importing `fraudkernel` needs only the core install (numpy, pandas,
pyarrow, scikit-learn); the `viz`, `ml` and `llm` extras add charts, gradient boosting and live model calls.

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

## Features

::: fraudkernel.features

## Baselines

::: fraudkernel.baselines

## Algogen™ recipes

::: fraudkernel.algogen

## Chart style

::: fraudkernel.viz
