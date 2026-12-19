# Copyright 2022-2023 XProbe Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Regression test for the sixth review.

A member that retries its atomic abort after a failed first compare_set can
win the retry CAS with a commit decision published by the coordinator.  That
commit must be validated against the member's own join request id and then
follow the normal execute/ACK/release path.  The lint refactor renamed the
member-side ``joins`` variables; this path still built a local ``joins`` while
reading the uninitialized ``commit_joins`` and raised UnboundLocalError.
"""
from __future__ import annotations

import contextlib
import threading

from .test_nccl_mock import make_cluster
from .test_review_r2_fixes import _run_capture


def test_retry_abort_observes_commit():
    # Generous budgets: this test coordinates two threads with Events and
    # must not race free-threaded/slow CI schedulers into an early timeout.
    ranks, _ = make_cluster(2, timeout=2.0)
    root, member = [env.session.store for env in ranks]
    commit, abort = root.compare_set, member.compare_set
    retrying, committed = threading.Event(), threading.Event()
    calls = []

    def hold_commit(key, old, new, *args, **kwargs):
        if b'"decision":"commit"' in new:
            assert retrying.wait(10)
        result = commit(key, old, new, *args, **kwargs)
        committed.set()
        return result

    def retry_abort(key, old, new, *args, **kwargs):
        calls.append(key)
        if len(calls) == 1:
            raise OSError("first abort not applied")
        retrying.set()
        assert committed.wait(10)
        return abort(key, old, new, *args, **kwargs)

    root.compare_set = hold_commit
    member.compare_set = retry_abort
    try:
        results = _run_capture(
            [lambda e=e: e.session.create_default_group() for e in ranks],
            timeout=20,
        )
        assert len(calls) == 2
        assert all(r[0] == "ok" for r in results), results
        assert results[0][1].adapter.comm_id == results[1][1].adapter.comm_id
        assert all(len(e.recorder.of("nccl_init")) == 1 for e in ranks)
        assert all(e.session._control_failure is None for e in ranks)
    finally:
        for env in ranks:
            with contextlib.suppress(Exception):
                env.session.close(timeout=1.0)
