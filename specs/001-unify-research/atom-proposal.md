# Proposed FWBG research rule

Proposed opt-in molecule `com.github.haexmas.atoms.fwbg-research`. The rule is scoped to FWBG and its private research workspace.

> Every strategy evaluation MUST use the registered FWBG execution and accounting path for its trading model. Scripts, notebooks, dashboards and experiments MUST NOT implement separate fills, stop or target resolution, costs, position sizing, profit and loss, equity curves or performance metrics. They may provide input data, signal definitions and configuration. If a capability is missing, extend the shared implementation and verify it against hand-calculated fixtures before using it. Never import independently calculated strategy results.
>
> Before evaluating a new idea, record the market event, expected direction, observation horizon, reference population and decision criterion on the private card. Measure the phenomenon before choosing execution rules. A descriptive event study MUST use the registered analysis path and MUST NOT claim tradable performance. Record all variants including failures, enforce the cutoff before analysis, reserve the holdout for a frozen rule and keep private research outside the public repository.

## Adoption

Review the new molecule in the publisher first. The consumer proposal pins the full revision of the new molecule and opts in explicitly. Review the generated constitution and the replacement of the legacy script instructions together. A local draft alone does not activate this policy.
