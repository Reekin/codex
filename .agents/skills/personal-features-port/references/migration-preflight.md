# Migration preflight

## Before dispatch

Use the accepted checkout. Compare local tags with the fork and verify the target tag against
upstream. Fetch missing refs without moving acceptance tags. From the repository root run:

```text
python .agents/skills/personal-features-port/scripts/port_preflight.py --target rust-vX.Y.Z
```

This reads local Git objects only. Omit the target to audit the current launch. For historical
analysis use `--launch personal/integration/<revision>`; this bypasses the HEAD check. Add
`--feature <branch-stem>` for one feature including generated paths. Resolve missing ancestry
or an ambiguous delivery from the first-parent history before choosing a replay base.

For each feature, inspect the listed merges in order with `git diff <merge>^1 <merge>`.
This shows what entered integration, including conflict resolutions. A later fix may have its
own merge; a feature based on an existing integration may include unrelated features.
Use the report to narrow the review:

- **I**: `git diff <feature-tag> <launch-tag> -- <path>`. Separate required wiring and
  assertions from unrelated edits in shared files. Check direct integration commits too:
  they can add files outside the feature's delivered paths.
- **U**: `git diff <old-upstream> <target> -- <path>`. Also inspect
  `git diff --diff-filter=AR --name-status <old-upstream> <target> -- <subsystem>`.
  Trace new callers in these added or renamed files: lifecycle hooks such as history
  replacement can move outside all previously delivered paths.

Record each shared decision once in the temporary brief: old behavior, target seam, owning
feature or integrator, and observable check. Give each agent only its relevant rows and refs.
Check these shared prerequisites once:

- Compare the pinned Rust toolchain, feature registration fields, configuration schema and
  build helpers with target upstream. Check the target's required binaries and runtime assets
  against the release and validation workflows.
- Run the acceptance harness with `--self-test`. Check a default path on a matching upstream
  package when available, omitting downstream-only settings. Exercise personal settings in
  an isolated config file: the CLI override vocabulary can be frozen independently.
- Locate the target's protocol writer, generated SDK outputs and platform prerequisites.
  Assign one owner to regenerate combined exports. On Windows check the native toolchain
  and checkout path lengths early. Keep dependency pins intact in the delivered tree.

## Before shared validation

Use the feature references for semantics. Check the following boundaries when present, even
where Git merged without conflicts:

| Interaction | Evidence to carry into the composed run |
| --- | --- |
| Model routing, local cleanup, usage | Switch model mid-turn with budget mode on and off. Compare manual and automatic routing, recall visibility, reasoning retention, overhead and the reported threshold for the active model. |
| Request preparation, transport, recovery | Trace the same input through HTTP, WebSocket delta comparison and full resend. Check repeated images after history replacement, upload retries and the final byte limit. |
| Stream competition, resampling, empty answers | Check partial output, selected connection, retry accounting and exactly one final answer across resampling and continuation errors. |
| Tool exposure and image options | Capture the actual custom-provider image request with explicit options as well as the tool declaration and flag-off path. |
| Native execution, recall and review | Check router constructors and call sites, including test-only callers, with both features present. |
| Subagents, turn closure and history | Verify identity and continuation across interruption, resume and fork in both history projections. |

Compare each handoff against the merged tree. Remove standalone substitutes, restore composition
tests and inspect shared struct initializers. When multiple branches changed protocol types,
regenerate both exports and the SDK from the merged sources and verify representative fields
from each branch. Record the composed SHA, CI run, package identity and outstanding checks in
the temporary handoff for resumption.
