# Copyright 2022-2023 XProbe Inc.
# derived from copyright 1999-2021 Alibaba Group Holding Ltd.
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


class XoscarError(Exception):
    pass


class ActorError(XoscarError):
    """Base class of errors describing a failure of a remote actor call.

    Callers can use :attr:`retryable` to decide whether retrying the same
    call has a chance to succeed.
    """

    #: Whether a caller may retry the operation and see it succeed.
    retryable = False


class ActorUnavailableError(ActorError):
    """The destination is currently unreachable (process restarting, connection lost).

    The call may have been executed or not; retrying is allowed but can
    duplicate side effects (at-least-once semantics).
    """

    retryable = True


class ActorDiedError(ActorError):
    """The target actor is known to be gone.

    Retrying against the same actor is useless; the caller should decide
    whether to recreate it or fall back.
    """

    retryable = False

    def __init__(self, *args, reason: str | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        #: An optional machine readable reason, e.g. ``WORKER_DIED``.
        self.reason = reason


class ActorNotExist(ActorDiedError):
    pass


class ActorTimeoutError(ActorError):
    """The caller-side deadline of an actor call expired."""


class ReconstructWorkerError(XoscarError):
    pass


class ActorPoolNotStarted(XoscarError):
    pass


class ActorAlreadyExist(XoscarError):
    pass


class NoIdleSlot(XoscarError):
    pass


class NoFreeSlot(XoscarError):
    pass


class SlotStateError(XoscarError):
    pass


class ServerClosed(ActorUnavailableError):
    """A connection to a remote pool was closed.

    Kept for backward compatibility: it is now a kind of
    :class:`ActorUnavailableError`, so new code can catch the parent class.
    """


class CannotCancelTask(XoscarError):
    pass


class SendMessageFailed(ActorUnavailableError):
    # The failure usually means the message/result could not be serialized,
    # which retrying would not fix.
    retryable = False


class Return(XoscarError):
    def __init__(self, value):
        self.value = value
