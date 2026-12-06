use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn main() {
    // Also notice unstaged/untracked source and ref changes in linked worktrees.
    // A deliberately absent input asks Cargo to refresh this inexpensive probe on each build.
    println!("cargo:rerun-if-changed=.jolteon-version-probe");
    let commit = git(&["rev-parse", "--verify", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let dirty = git(&["status", "--porcelain", "--untracked-files=normal"])
        .map(|s| if s.is_empty() { "false" } else { "true" })
        .unwrap_or("unknown");
    println!("cargo:rustc-env=JOLTEON_COMMIT={commit}");
    println!("cargo:rustc-env=JOLTEON_DIRTY={dirty}");
}
