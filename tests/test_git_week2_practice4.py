"""Week 2, Day 4 — Git branch + PR workflow.

Same Member/Claims world as Diagram #1 and the Week 2 DB/NoSQL sets.
No GitHub needed: every test drives real `git` in a throwaway repo under
tmp_path, so the branch/commit/merge mechanics are verified, not sketched.
The real PR (branch -> PR -> merge on GitHub) is the last step, done by
hand in the ai-qa-sprint repo — the commands for it are at the bottom.

Run: `pytest tests/test_git_week2_practice4.py -q` — expect 7 passed.
"""

import subprocess

import pytest


def git(repo, *args):
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    """A tiny repo on main with one committed claim-status test."""
    git(tmp_path, "init", "-b", "main")
    git(tmp_path, "config", "user.name", "Ravi Kalagara")
    git(tmp_path, "config", "user.email", "ravikalagara3018@gmail.com")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_claim_status.py").write_text(
        'def test_claim_status_is_approved():\n'
        '    assert {"claim_id": "C123", "status": "approved"}["status"]'
        ' == "approved"\n'
    )
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "test: claim status happy path")
    return tmp_path


def make_feature_branch(repo, name="feature/claims-503-contract"):
    git(repo, "checkout", "-b", name)
    (repo / "tests" / "test_claim_status.py").write_text(
        (repo / "tests" / "test_claim_status.py").read_text()
        + "\n\ndef test_claims_down_is_503():\n"
        '    assert {"status_code": 503}["status_code"] == 503\n'
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", "test: claims-down returns 503, not a total outage")
    return name


def test_branch_created_from_main_and_checked_out(repo):
    branch = make_feature_branch(repo)
    assert git(repo, "branch", "--show-current") == branch
    assert git(repo, "log", "--oneline", "main").count("\n") == 0  # 1 commit
    assert len(git(repo, "log", "--oneline").splitlines()) == 2


def test_feature_commit_lands_only_on_branch_not_main(repo):
    make_feature_branch(repo)
    git(repo, "checkout", "main")
    text = (repo / "tests" / "test_claim_status.py").read_text()
    assert "test_claims_down_is_503" not in text
    assert "test_claim_status_is_approved" in text


def test_merge_no_ff_brings_feature_to_main_like_a_pr(repo):
    branch = make_feature_branch(repo)
    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", branch, "-m", f"Merge PR: {branch}")
    text = (repo / "tests" / "test_claim_status.py").read_text()
    assert "test_claims_down_is_503" in text
    assert "Merge PR" in git(repo, "log", "--oneline", "-1")


def test_branch_naming_and_commit_message_conventions():
    """The conventions a reviewer checks before approving a PR."""
    def branch_ok(name):
        return name.startswith(("feature/", "fix/", "test/")) and " " not in name

    def commit_ok(msg):
        return msg.split(":")[0] in {"test", "feat", "fix", "docs", "chore"}

    assert branch_ok("feature/claims-503-contract")
    assert not branch_ok("my stuff")
    assert commit_ok("test: claims-down returns 503, not a total outage")
    assert not commit_ok("updated stuff")


def test_working_tree_clean_after_merge_and_branch_deleted(repo):
    branch = make_feature_branch(repo)
    git(repo, "checkout", "main")
    git(repo, "merge", "--no-ff", branch, "-m", f"Merge PR: {branch}")
    git(repo, "branch", "-d", branch)
    assert git(repo, "status", "--porcelain") == ""
    assert branch not in git(repo, "branch")


def test_pr_checklist_blocks_a_direct_push_to_main():
    """Pre-merge gate, in code: main stays protected, PRs carry the proof."""
    def pr_ready(branch, tests_passed, reviewed, base="main"):
        blockers = []
        if branch == base:
            blockers.append("work done directly on main — use a branch")
        if not tests_passed:
            blockers.append("tests not green")
        if not reviewed:
            blockers.append("no reviewer approval")
        return blockers

    assert pr_ready("main", True, True) == [
        "work done directly on main — use a branch"
    ]
    assert pr_ready("feature/x", False, True) == ["tests not green"]
    assert pr_ready("feature/x", True, True) == []


def test_clean_folder_structure_for_the_8_to_10_test_suite(tmp_path):
    """The Week 2 deliverable: the suite lives in a clean layout, not one
    flat folder — the same layout Week 7 names for the framework."""
    layout = ["tests", "pages", "apis", "utils", "fixtures", "reports",
              "config"]
    for folder in layout:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / ".gitkeep").write_text("")
    for folder in layout:
        assert (tmp_path / folder).is_dir()
    assert len(list(tmp_path.iterdir())) == len(layout)


# --- Do this for real in ai-qa-sprint (Ravi's hands, ~10 min) -----------
# git checkout -b feature/git-workflow-practice
# git add tests/test_git_week2_practice4.py
# git commit -m "test: git branch + PR workflow practice (Week 2, Day 4)"
# git push -u origin feature/git-workflow-practice
# Open the PR on GitHub, check the CI run is green, merge, delete branch.
# That merged PR is the checkpoint evidence for Fri Nov 20.
