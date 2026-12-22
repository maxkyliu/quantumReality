# API

The package is layered: each layer imports only from those below it. The UI and the figures
read only from `RunResult` and never compute physics themselves.

## Configuration

::: qreality.config.schema.ExperimentConfig

::: qreality.config.feedback.FeedbackConfig

::: qreality.config.io

## Running experiments

::: qreality.experiments.runner.run_experiment

::: qreality.experiments.result.RunResult

::: qreality.experiments.sweeps
    options:
      members: [SweepSpec, run_sweep, load_sweep, with_parameter]

::: qreality.experiments.consensus
    options:
      members: [run_consensus, load_consensus, stage_rows]

::: qreality.experiments.expectations
    options:
      members: [Check, verify_library, lookup]

## Physical layer

::: qreality.physics.states

::: qreality.physics.gates

::: qreality.physics.channels

::: qreality.physics.partial_trace

::: qreality.physics.actions

## Records layer

::: qreality.information.entropy

::: qreality.information.coherence

::: qreality.information.classical

::: qreality.information.redundancy

## Observer layer

::: qreality.observers.inference

::: qreality.observers.metrics

::: qreality.observers.feedback
    options:
      members: [feedback_section, FeedbackSection, apply_action, state_hash]

## Export

::: qreality.export.bundle

::: qreality.export.tables
