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

import asyncio
from unittest import mock

import pytest

from ..backends.communication import ChannelType
from ..backends.core import ActorCaller
from ..backends.message import DeserializeMessageFailed, ResultMessage, new_message_id
from ..backends.router import Router
from ..errors import ServerClosed


@pytest.mark.asyncio
@mock.patch.object(Router, "get_client")
async def test_send_when_close(fake_get_client):
    class FakeClient:
        def __init__(self):
            self.closed = False
            self.send_num = 0
            self._messages = asyncio.Queue()
            self.dest_address = "test"
            self.channel_type = ChannelType.local

        async def send(self, message):
            await self._messages.put(message)
            self.send_num += 1
            if self.send_num >= 3:
                raise ConnectionError("test")

        async def recv(self, *args, **kwargs):
            await asyncio.sleep(3)
            res = await self._messages.get()
            return res

        async def close(self):
            self.closed = True

    fake_client = FakeClient()
    fake_get_client.side_effect = lambda *args, **kwargs: fake_client

    class FakeMessage:
        def __init__(self, id_num):
            self.message_id = id_num

    caller = ActorCaller()

    router = Router(
        external_addresses=["test1"],
        local_address="test2",
    )
    futures = []
    for index in range(2):
        futures.append(
            await caller.call(
                router=router,
                dest_address="test1",
                message=FakeMessage(index),
                wait=False,
            )
        )

    with pytest.raises(ServerClosed):
        # Just wait _list run.
        await asyncio.sleep(1)
        await caller.call(
            router=router, dest_address="test1", message=FakeMessage(2), wait=False
        )

    res0 = await futures[0]
    assert res0.message_id == 0

    with pytest.raises(ServerClosed):
        await futures[1]


@pytest.mark.asyncio
@mock.patch.object(Router, "get_client")
async def test_cancelled_call_does_not_affect_others(fake_get_client):
    class FakeClient:
        dest_address = "test"
        channel_type = ChannelType.local

        def __init__(self):
            self.closed = False
            self.replies = asyncio.Queue()

        async def send(self, message):
            pass

        async def recv(self):
            reply = await self.replies.get()
            if isinstance(reply, Exception):
                raise reply
            return reply

        async def close(self):
            self.closed = True

    client = fake_get_client.return_value = FakeClient()
    caller = ActorCaller()
    router = Router(external_addresses=["test1"], local_address="test2")

    async def call():
        # the content of the request does not matter here
        request = ResultMessage(new_message_id(), None)
        task = asyncio.create_task(caller.call(router, "test1", request))
        await asyncio.sleep(0.1)
        return request.message_id, task

    cancelled_id, cancelled = await call()
    other_id, other = await call()
    _, pending = await call()
    cancelled.cancel()
    await asyncio.wait([cancelled])

    # fail to deserialize the reply of the cancelled call
    error = DeserializeMessageFailed(cancelled_id)
    error.__cause__ = ValueError()
    client.replies.put_nowait(error)
    client.replies.put_nowait(ResultMessage(other_id, "result"))
    assert (await asyncio.wait_for(other, 5)).result == "result"

    # the server is closed before it replied to another cancelled call
    _, cancelled = await call()
    _, last = await call()
    cancelled.cancel()
    await asyncio.wait([cancelled])
    client.replies.put_nowait(EOFError())
    for task in (pending, last):
        with pytest.raises(ServerClosed):
            await asyncio.wait_for(task, 5)
