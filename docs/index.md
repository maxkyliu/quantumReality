# qreality

A research simulator for decoherence, Quantum Darwinism (redundant environmental records) and
observer inference. It asks how information about a quantum system spreads into its
environment, what observers can learn from pieces of that environment, and when their
conclusions agree.

The code keeps three layers apart and never lets one stand in for another:

| Layer | What it holds | Where |
|---|---|---|
| **Physical** | the joint quantum state of system S and environment E, and its decoherence | `qreality.physics` |
| **Records** | how much each environment fragment F reveals about S's pointer observable, and the redundancy R_δ | `qreality.information` |
| **Observer** | what each observer measured, believes (a Bayesian posterior) and agrees on | `qreality.observers` |

A fourth, explicit interface, **feedback**, is the only path from the observer layer back to
the physical state. Every intervention is a named quantum channel recorded in a log.

## Where to start

- [Installation and use](installation.md): install, run an experiment, open the UI.
- [Experiment library](experiments.md): Experiments 1–8 and the MVP scenarios, with commands.
- [Definitions](spec/definitions.md): every quantity, equation and convention.
- [Validation](validation.md): how each success criterion of the proposal is demonstrated.
- [Research report (D8)](report/d8_report.md): findings, kept apart as reproduced theory,
  simulation observations and open questions.
- [Limitations](limitations.md): what the model does not cover, and claims it cannot make.

!!! note "Scope"
    The simulator demonstrates known mechanisms (decoherence, einselection, Quantum Darwinism)
    in small, exactly solvable circuit models. It does not show that observation creates
    reality. In every run the physical state is fixed before any observer looks.
