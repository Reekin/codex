"""Read-only inventory of accepted features, integration edits and upstream changes."""
import argparse
from pathlib import Path
import re
import subprocess
import tomllib


ROOT = Path(__file__).resolve().parents[4]
SKILL = Path(__file__).resolve().parents[1]
VERSION = r"(\d+\.\d+\.\d+)"


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=ROOT, encoding="utf-8", errors="replace"
    ).strip()


def latest(tags, name, version=None):
    series = VERSION if version is None else f"({re.escape(version)})"
    pattern = rf"personal/{re.escape(name)}/{series}(?:-r(\d+))?"
    matches = [m for tag in tags if (m := re.fullmatch(pattern, tag))]
    if not matches:
        raise ValueError(f"No local acceptance tag for {name}; check the fetched tags.")
    return max(matches, key=lambda m: (*map(int, m[1].split(".")), int(m[2] or 0)))[0]


def changed(a, b):
    return set(git("diff", "--name-only", "--no-renames", a, b, "--").splitlines())


def inventory(args):
    tags = git("tag", "--list", "personal/*").splitlines()
    launch = args.launch or latest(tags, "integration")
    if not re.fullmatch(rf"personal/integration/{VERSION}(?:-r\d+)?", launch) or launch not in tags:
        raise ValueError(f"Expected an existing integration acceptance tag: {launch}")
    if not args.launch and git("rev-parse", "HEAD") != git("rev-parse", launch + "^{}"):
        raise ValueError(f"HEAD differs from {launch}. Check worktrees before starting.")
    version = launch.split("/")[-1].split("-")[0]
    if args.launch:
        tags = git("tag", "--merged", launch, "--list", "personal/*").splitlines()
    base = "rust-v" + version
    target = args.target or base
    if not re.fullmatch("rust-v" + VERSION, target):
        raise ValueError(f"Expected a stable upstream tag: {target}")
    git("merge-base", "--is-ancestor", base, launch)
    print(f"Launch: {launch}   Upstream: {base} -> {target}")
    upstream = changed(base, target)
    for ref in dict.fromkeys((base, target)):
        toolchain = tomllib.loads(git("show", ref + ":codex-rs/rust-toolchain.toml"))
        print(f"{ref} Rust: {toolchain['toolchain']['channel']}")
    for path in sorted(upstream):
        if path.startswith((".github/actions/setup-", "scripts/codex_package/",
                            "codex-rs/app-server-protocol/scripts/", "codex-rs/utils/cli/src/")) or path in {
            "codex-rs/features/src/lib.rs", "codex-rs/Cargo.toml", "scripts/build_codex_package.py",
            "codex-rs/core/config.schema.json", "justfile",
        }:
            print("  inspect upstream:", path)

    registry = git("show", f"{launch}:{SKILL.relative_to(ROOT).as_posix()}/SKILL.md")
    features = re.findall(r"ft/([\w-]+)-<upstream-version>", registry)
    if not features or set(args.feature) - set(features):
        raise ValueError(f"Check feature names against the registry in {launch}")
    history = f"{base}..{launch}"
    merges = [line.split() for line in git(
        "log", "--first-parent", "--merges", "--format=%H %P", history
    ).splitlines()]
    print("\nDirect integration commits (review separately):")
    print(git("log", "--first-parent", "--no-merges", "--oneline", history))
    for name in args.feature or features:
        tag = latest(tags, name, version)
        git("merge-base", "--is-ancestor", tag, launch)
        # Earlier deliveries may have no tag; include all merges on this feature's main line.
        lineage = set(git("rev-list", "--first-parent", f"{base}..{tag}").splitlines())
        deliveries = [(m, parent) for m, parent, *sides in reversed(merges)
                      if lineage.intersection(sides)]
        if not deliveries:
            raise ValueError(f"Trace {tag} manually: no first-parent integration merge found.")
        paths = set().union(*(changed(parent, m) for m, parent in deliveries))
        delta = paths & changed(tag, launch)
        print(f"\n{tag}   merges: {' '.join(m[:10] for m, _ in deliveries)}")
        print(f"  {len(paths)} delivered paths; {len(delta)} differ in integration; "
              f"{len(paths & upstream)} touched by upstream")
        for path in sorted(delta | (paths & upstream)):
            if not args.feature and path.startswith("codex-rs/app-server-protocol/schema/"):
                continue
            print("  ", "I" if path in delta else "-", "U" if path in upstream else "-", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", help="local rust-vX.Y.Z tag; omit for a launch-only audit")
    parser.add_argument("--launch", help="explicit integration tag for a historical comparison")
    parser.add_argument("--feature", action="append", default=[], help="registry branch stem")
    try:
        inventory(parser.parse_args())
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
