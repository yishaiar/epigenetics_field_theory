---
name: validate-notebook
description: Run a target Jupyter notebook in its intended kernel and report whether every intended cell executes without errors. Use after notebook creation or when validating a notebook.
---

# Validate Notebook

Validate a notebook like a focused test target after notebook work is ready.
Invoke this skill deliberately, never after every edit. Success requires a
fresh full execution in the intended kernel with outputs saved from that run.
Source inspection, partial execution, and server health checks do not prove
that a notebook ran successfully.

## Identify and load the notebook

### Select the target

- Identify the notebook named by the user or changed by the current work. Run
  only that notebook unless broader coverage is requested.
- Determine the intended checkout, virtual environment, server URL, kernel,
  and exact worktree path.
  Confirm that the kernel executable and imported local package resolve to
  that checkout. Do not treat an isolated MCP kernel as the intended project
  kernel unless its executable and imports prove that it is.

### Check server access and provenance before execution

Before execution, confirm the Jupyter server can open and read the target
notebook through MCP. If notebook open/read returns 404 for
`/api/collaboration/session/...`, check that `jupyter-collaboration` is
installed and enabled on that server, then restart the backend if authorized
and retry the MCP read. If MCP warns about collaboration-version compatibility,
execute the provenance cell and read it back through MCP; confirm its fresh
execution count persisted before starting the full run.

### Check the in-memory notebook

1. Connect to the requested notebook (in-memory) and check the notebook’s path,
   whether it’s active in the editor with unsaved edits and a small source
   fingerprint.
2. If the in-memory notebook is empty, its path is wrong, or its fingerprint
   differs, compare all cell IDs and source with the on-disk notebook.
3. If they differ, reload the saved notebook into memory, then verify the full
   fingerprint once before running.

### Recover an MCP mismatch

- Compare the in-memory notebook's canonical path directly with the requested
  on-disk path before using it.
- If MCP cannot confirm that the in-memory notebook matches the saved revision,
  compare all cell IDs and source even when the small fingerprint matches.
- Preserve unsaved edits. Unuse stale MCP handles and close any stale Jupyter
  session for the same path before reconnecting.
- Reconnect to the existing notebook; never use `mode="create"` for an
  existing file. Confirm the connected kernel belongs to the Jupyter session
  for that path. Stop if the path or full fingerprint still differs.

### Confirm provenance

- Confirm the provenance cell reports the kernel executable, working directory,
  and package path, and asserts that the path is inside the worktree.
- If the check is absent, return the notebook to `/execute-new-notebook-code`;
  an external shell import is not a substitute.

## Execute in the intended kernel

1. Restart the target notebook's kernel through Jupyter MCP.
2. Use MCP **Run All** when available. Otherwise, execute every code cell
   through MCP in notebook order.
3. Wait until execution finishes and the kernel is idle.
4. Do not use existing outputs, a partial cell run, or a command that executes
   notebook source outside Jupyter as proof of success.

## Inspect and report

1. Inspect fresh outputs from the provenance cell and each feature cell.
2. Confirm the kernel, working directory, and package path match the intended
   environment. Inspect every error output and traceback.
3. On failure, save the notebook if its output is useful.
4. Report the failing cell, full relevant traceback, checkout, source tree,
   working directory, and kernel.
5. If execution fails or cannot complete, mark the notebook unvalidated or
   failing. Continue debugging when authorized; do not claim success or invoke
   other skills from this skill.
6. On success, save the notebook. Confirm every code cell has a fresh
   execution count and no error output.
7. Remove stale failed output from the notebook.
8. Validate the saved notebook with `nbformat` and run `git diff --check`.
   These checks cannot replace full execution.
9. In a worktree, confirm the provenance output names the intended checkout.
10. When adding a public package export, clear cached package modules before
   import or restart the kernel to avoid importing from a sibling checkout.

Report success only with the notebook path, server URL, kernel executable,
imported package path, and confirmation that a fresh full MCP execution
completed without cell errors.
