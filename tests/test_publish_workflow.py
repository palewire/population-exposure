"""Tests for the trusted-publishing workflow configuration."""

from __future__ import annotations

import re
from pathlib import Path

PUBLISH_ACTION_SHA = "7245906fb61fa33a13554f9d5fb856fe61758086"


def test_publish_jobs_share_a_pinned_action_with_metadata_checks() -> None:
    """Keep both package indexes on the approved publisher action.

    Args:
        None.

    Returns:
        None.

    Examples:
        This test reads the publish workflow from the repository checkout.
    """
    workflow = (
        Path(__file__).resolve().parents[1] / ".github" / "workflows" / "publish.yml"
    ).read_text(encoding="utf-8")

    action_pins = re.findall(
        r"^\s*uses: pypa/gh-action-pypi-publish@([0-9a-f]{40})\s*$",
        workflow,
        flags=re.MULTILINE,
    )
    metadata_verification_disabled = re.compile(
        r"""(?im)^\s*verify[-_]metadata:\s*(?:["']?false["']?)(?:\s+#.*)?\s*$"""
    )

    assert action_pins == [PUBLISH_ACTION_SHA, PUBLISH_ACTION_SHA]
    assert not metadata_verification_disabled.search(workflow)


def test_candidate_checks_use_one_commit_before_publishing() -> None:
    """Require the package and documentation checks to share the candidate commit.

    Examples:
        This test checks the release and documentation workflow files.
    """
    workflow_dir = Path(__file__).resolve().parents[1] / ".github" / "workflows"
    publish = (workflow_dir / "publish.yml").read_text(encoding="utf-8")
    docs = (workflow_dir / "docs.yaml").read_text(encoding="utf-8")
    docs_build = (workflow_dir / "docs-build.yml").read_text(encoding="utf-8")

    assert "ref: ${{ github.sha }}" in publish
    assert "ref: ${{ github.sha }}" in docs_build
    assert 'test "$GITHUB_REF" = "refs/tags/$RELEASE_TAG"' in publish
    assert "run: make manifest-check" in publish
    assert "run: make package-check PACKAGE_DIST=dist" in publish
    assert "uses: ./.github/workflows/docs-build.yml" in publish
    assert "uses: ./.github/workflows/docs-build.yml" in docs
    assert "workflow_call:" in docs_build
    assert "workflow_call:" not in docs
    assert "permissions:\n  contents: read" in docs_build
    assert "id-token: write" not in docs_build
    assert "actions: read" not in docs_build
    assert publish.count("needs: [build, release-docs]") == 2
    assert "environment: docs-production" not in publish

    assert "needs: publish-pypi" in publish
    assert 'gh workflow run docs.yaml --repo "$GITHUB_REPOSITORY" --ref main' in publish
    assert '-f "release_run_id=$GITHUB_RUN_ID"' in publish
    assert "github.ref == 'refs/heads/main'" in docs
    assert (
        'select(.event == "release" and .head_repository.full_name == .repository.full_name)'
        in docs
    )
    assert 'test "$release_workflow" = "$workflow_id"' in docs
    assert (
        r"select(.name == \"Publish to PyPI\" and .conclusion == \"success\")" in docs
    )
    assert "needs: verify-release" in docs
    assert "if: needs.verify-release.outputs.published == 'true'" in docs
    assert "run-id: ${{ inputs.release_run_id }}" in docs
    assert "artifact-ids: ${{ inputs.release_artifact_id }}" in docs
    assert "name: release-candidate" not in docs
    assert "inputs.deploy_main &&" in docs
    assert (
        "cancel-in-progress: ${{ !inputs.release_run_id && !inputs.deploy_main }}"
        in docs
    )
    assert "needs: build" in docs
    assert "artifact-ids: ${{ needs.build.outputs.artifact-id }}" in docs
    assert "name: release-candidate-${{ github.run_attempt }}" in docs_build
    assert "value: ${{ jobs.build.outputs.artifact-id }}" in docs_build
    assert (
        "artifact-id: ${{ steps.upload-release-candidate.outputs.artifact-id }}"
        in docs_build
    )
    assert "ARTIFACT_ID: ${{ needs.release-docs.outputs.artifact-id }}" in publish
    assert "ARTIFACT_ID: ${{ needs.publish-pypi.outputs.docs-artifact-id }}" in publish
    assert "Record documentation artifact $ARTIFACT_ID" in docs
    assert '-f "release_artifact_id=$ARTIFACT_ID"' in publish
    assert (
        "PUBLISH_ATTEMPT: ${{ needs.publish-pypi.outputs.publish-attempt }}" in publish
    )
    assert '-f "release_run_attempt=$PUBLISH_ATTEMPT"' in publish
    assert "environment: docs-production" in docs
