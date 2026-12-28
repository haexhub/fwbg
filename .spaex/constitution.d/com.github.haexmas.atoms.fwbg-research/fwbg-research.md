---
id: fwbg-research
kind: constitution_fragment
atom_source: fwbg-research
tags: [fwbg, research, backtesting]
---
# FWBG research and execution

Every strategy evaluation MUST use the registered FWBG execution and accounting path for its trading model. Scripts, notebooks, dashboards and experiments MUST NOT implement separate fills, stop or target resolution, costs, position sizing, profit and loss, equity curves or performance metrics. They may provide input data, signal definitions and configuration. If a capability is missing, extend the shared implementation and verify it against hand-calculated fixtures before using it. Never import independently calculated strategy results.

Before evaluating a new idea, record the market event, expected direction, observation horizon, reference population and decision criterion on the private card. Measure the phenomenon before choosing execution rules. A descriptive event study MUST use the registered analysis path and MUST NOT claim tradable performance. Record all variants including failures, enforce the cutoff before analysis, reserve the holdout for a frozen rule and keep private research outside the public repository.
