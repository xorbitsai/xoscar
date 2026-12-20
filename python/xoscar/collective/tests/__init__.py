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

import contextlib
import time


def _join_all(*processes, timeout=90.0):
    """Join legacy ``multiprocessing.Process`` ranks with a shared deadline.

    Previously this helper called ``join()`` without a timeout, so a rank that
    raised before its peers left pytest hung forever.  On timeout or failure
    every remaining rank is terminated ``finally``-style and the exit codes are
    reported so the root cause is visible in the failure message.
    """
    deadline = time.monotonic() + timeout
    timed_out = False
    for process in processes:
        process.join(max(0.0, deadline - time.monotonic()))
        if process.is_alive():
            timed_out = True
    if timed_out:
        for process in processes:
            if process.is_alive():
                with contextlib.suppress(Exception):
                    process.terminate()
        for process in processes:
            process.join(5.0)
        for process in processes:
            if process.is_alive():
                with contextlib.suppress(Exception):
                    process.kill()
                process.join(1.0)
    exitcodes = [process.exitcode for process in processes]
    assert not timed_out, f"ranks timed out after {timeout}s: exitcodes={exitcodes}"
    assert exitcodes == [0] * len(processes), f"rank exit codes: {exitcodes}"
