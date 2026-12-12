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

from ..errors import (
    ActorDiedError,
    ActorError,
    ActorNotExist,
    ActorTimeoutError,
    ActorUnavailableError,
    SendMessageFailed,
    ServerClosed,
    XoscarError,
)


def test_actor_error_hierarchy():
    # all actor lifecycle failures share one base class so callers can catch
    # a single exception while still being able to distinguish the cases
    assert issubclass(ActorUnavailableError, ActorError)
    assert issubclass(ActorDiedError, ActorError)
    assert issubclass(ActorTimeoutError, ActorError)
    assert issubclass(ActorError, XoscarError)


def test_retryable_flags():
    assert ActorUnavailableError.retryable is True
    assert ActorDiedError.retryable is False
    assert ActorTimeoutError.retryable is False


def test_backward_compatible_errors():
    # old catch sites must keep working
    assert issubclass(ServerClosed, ActorUnavailableError)
    assert ServerClosed.retryable is True
    # sending a message failed, usually because the payload cannot be
    # serialized: retrying the same call would not help
    assert issubclass(SendMessageFailed, ActorUnavailableError)
    assert SendMessageFailed.retryable is False
    # a missing actor is a permanent (non-retryable) condition
    assert issubclass(ActorNotExist, ActorDiedError)
    assert ActorNotExist.retryable is False


def test_actor_died_error_reason():
    exc = ActorDiedError("actor is gone", reason="WORKER_DIED")
    assert exc.reason == "WORKER_DIED"
    assert str(exc) == "actor is gone"
    # the reason is optional
    assert ActorDiedError("boom").reason is None
