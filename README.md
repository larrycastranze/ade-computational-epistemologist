# Mesh agent task queue + design docs

Role in Larry's edge-mesh pipeline (assigned 2026-12-22, old contents cleared by owner instruction):

- Agent task queue: work items for mesh agents are filed as GitHub Issues here; agents claim, progress, and close them. Human-readable mirror of the mesh task objects.
- Design docs and backlog: architecture notes, upgrade backlog, and design decisions that agents and Larry both read.
- Code lives in the private main pipeline repo; built artifacts live in the releases repo. This repo is coordination only.

## Conventions

- One issue per task, title prefixed with the owning node/agent when known.
- Close with a result summary and links to commits/artifacts.
