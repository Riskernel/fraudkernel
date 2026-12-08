# lebichot_cl drift summary: cnp_card_testing, seed 0, 200000 events (NOT the frozen spec)

Precision among the top 10 alerts per test day, 7-day label delay, test days 107 to 179. plasticity_mean averages the matrix cells within 7 days of the diagonal, diagonal_mean the diagonal (the model in use that day), regret_mean the paper's regret (Eq. 5) over cells more than 7 days above the diagonal (positive = a later model did worse on that day than the model that had just received its labels). Simulated data: the numbers do not reproduce the paper's.

Label delay: this is the paper's idealised protocol. On day t the model absorbs the final label of every event of day t - 7, whatever date that label really arrived in the simulated world, so labels that arrive later than that are used earlier than a team could have seen them. In this run 91.5% of the fraud labels of the absorbed days arrived after the day they were absorbed (computed from the world's label times). The matrix measures the paper's setting, not what a team could observe. The same holds for the replay inside `fit`, which uses the labels as of the training cutoff. The cutoff falls inside a day, so the first replayed day can be served by a model whose delay is not exactly 7 days. regret_cells counts the cells whose reference accuracy is positive, so it differs by strategy and the regret_means average different cells.

| strategy | plasticity_mean | diagonal_mean | regret_mean | regret_cells |
|---|---|---|---|---|
| batch | 0.1567 | 0.1575 | 0.0000 | 1559.0000 |
| retrain | 0.1712 | 0.1671 | 0.0425 | 1916.0000 |
| finetune | 0.0824 | 0.0712 | 0.4016 | 1663.0000 |
| frz | 0.0703 | 0.0658 | -0.2985 | 949.0000 |
| frze | 0.1531 | 0.1575 | 0.0176 | 1705.0000 |
