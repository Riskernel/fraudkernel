# API reference

Generated from the docstrings of the installed package. Importing `fraudlab` needs only the core install (numpy, pandas,
pyarrow, scikit-learn); the `viz`, `ml` and `llm` extras add charts, gradient boosting and live model calls.

## Top level

::: fraudlab
    options:
      members:
        - make
        - list_scenarios
        - __version__

## Simulator

::: fraudlab.sim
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

::: fraudlab.eval

## Features

::: fraudlab.features

## Baselines

::: fraudlab.baselines

## Algogen™ recipes

::: fraudlab.algogen

## Chart style

::: fraudlab.viz
