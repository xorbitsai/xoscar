/* Copyright 2022-2023 XProbe Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

      http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License. */
#include "tcp_store.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <condition_variable>
#include <exception>
#include <fcntl.h>
#include <iostream>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>

// TODO: Currently not support windows

#ifdef _WIN32
#    include <io.h>
#    include <winsock2.h>
#else
#    include <poll.h>
#    include <unistd.h>
#endif

#ifdef _WIN32
#    include <win_sock_utils.hpp>
#else
#    include "unix_sock_utils.hpp"
#endif

#include "socket.h"

namespace xoscar {
namespace detail {
namespace {

// Abstract base class to handle thread state for TCPStoreMasterDaemon and
// TCPStoreWorkerDaemon. Contains the windows/unix implementations to signal a
// shutdown sequence for the thread
class BackgroundThread {
public:
    explicit BackgroundThread(Socket &&storeListenSocket);

    virtual ~BackgroundThread() = 0;

protected:
    void dispose();

    Socket storeListenSocket_;
    std::thread daemonThread_{};
    std::vector<Socket> sockets_{};
#ifdef _WIN32
    const std::chrono::milliseconds checkTimeout_
        = std::chrono::milliseconds{10};
    HANDLE ghStopEvent_{};
#else
    std::array<int, 2> controlPipeFd_{{-1, -1}};
#endif

private:
    // Initialization for shutdown signal
    void initStopSignal();
    // Triggers the shutdown signal
    void stop();
    // Joins the thread
    void join();
    // Clean up the shutdown signal
    void closeStopSignal();
};

// Background thread parent class methods
BackgroundThread::BackgroundThread(Socket &&storeListenSocket)
    : storeListenSocket_{std::move(storeListenSocket)} {
    // Signal instance destruction to the daemon thread.
    initStopSignal();
}

BackgroundThread::~BackgroundThread() = default;

// WARNING:
// Since we rely on the subclass for the daemon thread clean-up, we cannot
// destruct our member variables in the destructor. The subclass must call
// dispose() in its own destructor.
void BackgroundThread::dispose() {
    // Stop the run
    stop();
    // Join the thread
    join();
    // Close unclosed sockets
    sockets_.clear();
    // Now close the rest control pipe
    closeStopSignal();
}

void BackgroundThread::join() { daemonThread_.join(); }

#ifdef _WIN32
void BackgroundThread::initStopSignal() {
    ghStopEvent_ = CreateEvent(NULL, TRUE, FALSE, NULL);
    if (ghStopEvent_ == NULL) {
        XOSCAR_CHECK(false,
                     "Failed to create the control pipe to start the "
                     "BackgroundThread run");
    }
}

void BackgroundThread::closeStopSignal() { CloseHandle(ghStopEvent_); }

void BackgroundThread::stop() { SetEvent(ghStopEvent_); }
#else
void BackgroundThread::initStopSignal() {
    if (pipe(controlPipeFd_.data()) == -1) {
        throw std::runtime_error("Failed to create the control pipe to start "
                                 "the BackgroundThread run");
    }
}

void BackgroundThread::closeStopSignal() {
    for (int fd : controlPipeFd_) {
        if (fd != -1) {
            ::close(fd);
        }
    }
}

void BackgroundThread::stop() {
    if (controlPipeFd_[1] != -1) {
        ::write(controlPipeFd_[1], "\0", 1);
        // close the write end of the pipe
        ::close(controlPipeFd_[1]);
        controlPipeFd_[1] = -1;
    }
}
#endif

enum class QueryType : uint8_t {
    SET,
    COMPARE_SET,
    GET,
    ADD,
    CHECK,
    WAIT,
    GETNUMKEYS,
    WATCH_KEY,
    DELETE_KEY,
    APPEND,
    MULTI_GET,
    MULTI_SET,
    // R4 Q06: erase all data keys starting with a prefix; replies int64 count.
    // Appended at the end so every existing opcode is unchanged.
    DELETE_PREFIX,
};

enum class CheckResponseType : uint8_t { READY, NOT_READY };

enum class WaitResponseType : uint8_t { STOP_WAITING };

enum class WatchResponseType : uint8_t {
    KEY_UPDATED,
    KEY_CREATED,
    KEY_DELETED,
    KEY_CALLBACK_REGISTERED,
    KEY_APPENDED,
};

// Separate thread that is only launched on master
class TCPStoreMasterDaemon : public BackgroundThread {
public:
    explicit TCPStoreMasterDaemon(Socket &&storeListenSocket);

    ~TCPStoreMasterDaemon() override;

private:
    void run();
    void queryFds(std::vector<struct pollfd> &fds);
    void query(int socket);

    // The master runs on a single thread so only
    // one handler can be executed at a time
    void setHandler(int socket);
    void compareSetHandler(int socket);
    void addHandler(int socket);
    void getHandler(int socket) const;
    void checkHandler(int socket) const;
    void getNumKeysHandler(int socket) const;
    void deleteHandler(int socket);
    void deletePrefixHandler(int socket);
    void waitHandler(int socket);
    void watchHandler(int socket);
    void appendHandler(int socket);
    void multiGetHandler(int socket);
    void multiSetHandler(int socket);

    bool checkKeys(const std::vector<std::string> &keys) const;
    // Helper function to alerts waiting workers, used in setHandler, getHandler
    void wakeupWaitingClients(const std::string &key);
    // Helper function used when the key is changed
    // used in setHandler, addHandler, getHandler, deleteHandler
    void sendKeyUpdatesToClients(const std::string &key,
                                 const enum WatchResponseType &type,
                                 const std::vector<uint8_t> &oldData,
                                 const std::vector<uint8_t> &newData);
    void doSet(const std::string &key, const std::vector<uint8_t> &newData);

    std::unordered_map<std::string, std::vector<uint8_t>> tcpStore_;
    // From key -> the list of sockets waiting on the key
    std::unordered_map<std::string, std::vector<int>> waitingSockets_;
    // From socket -> number of keys awaited
    std::unordered_map<int, size_t> keysAwaited_;
    // From key -> the list of sockets watching the key
    std::unordered_map<std::string, std::vector<int>> watchedSockets_;
};

// Simply start the daemon thread
TCPStoreMasterDaemon::TCPStoreMasterDaemon(Socket &&storeListenSocket)
    : BackgroundThread{std::move(storeListenSocket)} {
    daemonThread_ = std::thread{&TCPStoreMasterDaemon::run, this};
}

TCPStoreMasterDaemon::~TCPStoreMasterDaemon() { dispose(); }

void TCPStoreMasterDaemon::queryFds(std::vector<struct pollfd> &fds) {
    // Skipping the fds[0] and fds[1],
    // fds[0] is master's listening socket
    // fds[1] is control pipe's reading fd, it is not for Windows platform
    for (size_t fdIdx = CONNECT_SOCKET_OFFSET; fdIdx < fds.size(); ++fdIdx) {
        if (fds[fdIdx].revents == 0) {
            continue;
        }

        // Now query the socket that has the event
        try {
            query(fds[fdIdx].fd);
        } catch (...) {
            // There was an error when processing query. Probably an exception
            // occurred in recv/send what would indicate that socket on the
            // other side has been closed. If the closing was due to normal
            // exit, then the store should continue executing. Otherwise, if it
            // was different exception, other connections will get an exception
            // once they try to use the store. We will go ahead and close this
            // connection whenever we hit an exception here.

            // Remove all the tracking state of the close FD
            for (auto it = waitingSockets_.begin();
                 it != waitingSockets_.end();) {
                for (auto vecIt = it->second.begin();
                     vecIt != it->second.end();) {
                    if (*vecIt == fds[fdIdx].fd) {
                        vecIt = it->second.erase(vecIt);
                    } else {
                        ++vecIt;
                    }
                }
                if (it->second.empty()) {
                    it = waitingSockets_.erase(it);
                } else {
                    ++it;
                }
            }
            for (auto it = keysAwaited_.begin(); it != keysAwaited_.end();) {
                if (it->first == fds[fdIdx].fd) {
                    it = keysAwaited_.erase(it);
                } else {
                    ++it;
                }
            }
            fds.erase(fds.begin() + fdIdx);
            sockets_.erase(sockets_.begin() + fdIdx - CONNECT_SOCKET_OFFSET);
            --fdIdx;
            continue;
        }
    }
}

// query communicates with the worker. The format
// of the query is as follows:
// type of query | size of arg1 | arg1 | size of arg2 | arg2 | ...
// or, in the case of wait
// type of query | number of args | size of arg1 | arg1 | ...
void TCPStoreMasterDaemon::query(int socket) {
    QueryType qt;
    tcputil::recvBytes<QueryType>(socket, &qt, 1);
    if (qt == QueryType::SET) {
        setHandler(socket);

    } else if (qt == QueryType::COMPARE_SET) {
        compareSetHandler(socket);

    } else if (qt == QueryType::ADD) {
        addHandler(socket);

    } else if (qt == QueryType::GET) {
        getHandler(socket);

    } else if (qt == QueryType::CHECK) {
        checkHandler(socket);

    } else if (qt == QueryType::WAIT) {
        waitHandler(socket);

    } else if (qt == QueryType::GETNUMKEYS) {
        getNumKeysHandler(socket);

    } else if (qt == QueryType::DELETE_KEY) {
        deleteHandler(socket);

    } else if (qt == QueryType::WATCH_KEY) {
        watchHandler(socket);
    } else if (qt == QueryType::APPEND) {
        appendHandler(socket);
    } else if (qt == QueryType::MULTI_GET) {
        multiGetHandler(socket);
    } else if (qt == QueryType::MULTI_SET) {
        multiSetHandler(socket);
    } else if (qt == QueryType::DELETE_PREFIX) {
        deletePrefixHandler(socket);
    } else {
        throw std::runtime_error("Unexpected query type");
    }
}

void TCPStoreMasterDaemon::wakeupWaitingClients(const std::string &key) {
    auto socketsToWait = waitingSockets_.find(key);
    if (socketsToWait != waitingSockets_.end()) {
        for (int socket : socketsToWait->second) {
            if (--keysAwaited_[socket] == 0) {
                tcputil::sendValue<WaitResponseType>(
                    socket, WaitResponseType::STOP_WAITING);
            }
        }
        waitingSockets_.erase(socketsToWait);
    }
}

void TCPStoreMasterDaemon::sendKeyUpdatesToClients(
    const std::string &key,
    const enum WatchResponseType &type,
    const std::vector<uint8_t> &oldData,
    const std::vector<uint8_t> &newData) {
    for (int socket : watchedSockets_[key]) {
        tcputil::sendValue<WatchResponseType>(socket, type);
        tcputil::sendString(socket, key, true);
        tcputil::sendVector<uint8_t>(socket, oldData);
        tcputil::sendVector<uint8_t>(socket, newData);
    }
}

void TCPStoreMasterDaemon::doSet(const std::string &key,
                                 const std::vector<uint8_t> &newData) {
    std::vector<uint8_t> oldData;
    bool newKey = true;
    auto it = tcpStore_.find(key);
    if (it != tcpStore_.end()) {
        oldData = it->second;
        newKey = false;
    }
    tcpStore_[key] = newData;
    // On "set", wake up all clients that have been waiting
    wakeupWaitingClients(key);
    // Send key update to all watching clients
    newKey ? sendKeyUpdatesToClients(
        key, WatchResponseType::KEY_CREATED, oldData, newData)
           : sendKeyUpdatesToClients(
               key, WatchResponseType::KEY_UPDATED, oldData, newData);
}

void TCPStoreMasterDaemon::setHandler(int socket) {
    std::string key = tcputil::recvString(socket);
    std::vector<uint8_t> newData = tcputil::recvVector<uint8_t>(socket);
    doSet(key, newData);
}

void TCPStoreMasterDaemon::compareSetHandler(int socket) {
    std::string key = tcputil::recvString(socket);
    std::vector<uint8_t> currentValue = tcputil::recvVector<uint8_t>(socket);
    std::vector<uint8_t> newValue = tcputil::recvVector<uint8_t>(socket);

    auto pos = tcpStore_.find(key);
    if (pos == tcpStore_.end()) {
        if (currentValue.empty()) {
            tcpStore_[key] = newValue;

            // Send key update to all watching clients
            sendKeyUpdatesToClients(
                key, WatchResponseType::KEY_CREATED, currentValue, newValue);
            tcputil::sendVector<uint8_t>(socket, newValue);
        } else {
            // TODO: This code path is not ideal as we are "lying" to the caller
            // in case the key does not exist. We should come up with a working
            // solution.
            tcputil::sendVector<uint8_t>(socket, currentValue);
        }
    } else {
        if (pos->second == currentValue) {
            pos->second = std::move(newValue);

            // Send key update to all watching clients
            sendKeyUpdatesToClients(
                key, WatchResponseType::KEY_UPDATED, currentValue, pos->second);
        }
        tcputil::sendVector<uint8_t>(socket, pos->second);
    }
}

void TCPStoreMasterDaemon::addHandler(int socket) {
    std::string key = tcputil::recvString(socket);
    int64_t addVal = tcputil::recvValue<int64_t>(socket);

    bool newKey = true;
    std::vector<uint8_t> oldData;
    auto it = tcpStore_.find(key);
    if (it != tcpStore_.end()) {
        oldData = it->second;
        auto buf = reinterpret_cast<const char *>(it->second.data());
        auto len = it->second.size();
        addVal += std::stoll(std::string(buf, len));
        newKey = false;
    }
    auto addValStr = std::to_string(addVal);
    std::vector<uint8_t> newData
        = std::vector<uint8_t>(addValStr.begin(), addValStr.end());
    tcpStore_[key] = newData;
    // Now send the new value
    tcputil::sendValue<int64_t>(socket, addVal);
    // On "add", wake up all clients that have been waiting
    wakeupWaitingClients(key);
    // Send key update to all watching clients
    newKey ? sendKeyUpdatesToClients(
        key, WatchResponseType::KEY_CREATED, oldData, newData)
           : sendKeyUpdatesToClients(
               key, WatchResponseType::KEY_UPDATED, oldData, newData);
}

void TCPStoreMasterDaemon::getHandler(int socket) const {
    std::string key = tcputil::recvString(socket);
    auto data = tcpStore_.at(key);
    tcputil::sendVector<uint8_t>(socket, data);
}

void TCPStoreMasterDaemon::getNumKeysHandler(int socket) const {
    tcputil::sendValue<int64_t>(socket, tcpStore_.size());
}

void TCPStoreMasterDaemon::deleteHandler(int socket) {
    std::string key = tcputil::recvString(socket);
    auto it = tcpStore_.find(key);
    if (it != tcpStore_.end()) {
        std::vector<uint8_t> oldData = it->second;
        // Send key update to all watching clients
        std::vector<uint8_t> newData;
        sendKeyUpdatesToClients(
            key, WatchResponseType::KEY_DELETED, oldData, newData);
    }
    auto numDeleted = tcpStore_.erase(key);
    tcputil::sendValue<int64_t>(socket, numDeleted);
}

void TCPStoreMasterDaemon::deletePrefixHandler(int socket) {
    // R4 Q06: erase every data_ key that starts with `prefix` (the client
    // sends the normal store-prefixed key path, e.g. "/xoscar/<nonce>/...")
    // and reply with the number of keys removed. Watchers of each removed key
    // are notified exactly like single-key DELETE_KEY. Waiting sockets are not
    // tracked by key in a way that needs updating on delete (mirrors
    // deleteHandler). The master daemon is single-threaded, so the map cannot
    // change underneath this scan.
    std::string prefix = tcputil::recvString(socket);
    int64_t numDeleted = 0;
    for (auto it = tcpStore_.begin(); it != tcpStore_.end();) {
        const bool matches
            = it->first.size() >= prefix.size()
              && it->first.compare(0, prefix.size(), prefix) == 0;
        if (!matches) {
            ++it;
            continue;
        }
        std::vector<uint8_t> oldData = it->second;
        std::vector<uint8_t> newData;
        sendKeyUpdatesToClients(
            it->first, WatchResponseType::KEY_DELETED, oldData, newData);
        it = tcpStore_.erase(it);
        ++numDeleted;
    }
    tcputil::sendValue<int64_t>(socket, numDeleted);
}

void TCPStoreMasterDaemon::checkHandler(int socket) const {
    SizeType nargs = 0;
    tcputil::recvBytes<SizeType>(socket, &nargs, 1);
    std::vector<std::string> keys(nargs);
    //  for (const auto i : c10::irange(nargs)) {
    //    keys[i] = tcputil::recvString(socket);
    //  }
    for (auto &key : keys) {
        key = tcputil::recvString(socket);
    }
    // Now we have received all the keys
    if (checkKeys(keys)) {
        tcputil::sendValue<CheckResponseType>(socket, CheckResponseType::READY);
    } else {
        tcputil::sendValue<CheckResponseType>(socket,
                                              CheckResponseType::NOT_READY);
    }
}

void TCPStoreMasterDaemon::waitHandler(int socket) {
    SizeType nargs = 0;
    tcputil::recvBytes<SizeType>(socket, &nargs, 1);
    std::vector<std::string> keys(nargs);
    //  for (const auto i : c10::irange(nargs)) {
    //    keys[i] = tcputil::recvString(socket);
    //  }
    for (auto &key : keys) {
        key = tcputil::recvString(socket);
    }
    if (checkKeys(keys)) {
        tcputil::sendValue<WaitResponseType>(socket,
                                             WaitResponseType::STOP_WAITING);
    } else {
        int numKeysToAwait = 0;
        for (auto &key : keys) {
            // Only count keys that have not already been set
            if (tcpStore_.find(key) == tcpStore_.end()) {
                waitingSockets_[key].push_back(socket);
                numKeysToAwait++;
            }
        }
        keysAwaited_[socket] = numKeysToAwait;
    }
}

void TCPStoreMasterDaemon::watchHandler(int socket) {
    std::string key = tcputil::recvString(socket);

    // Record the socket to respond to when the key is updated
    watchedSockets_[key].push_back(socket);

    // Send update to TCPStoreWorkerDaemon on client
    tcputil::sendValue<WatchResponseType>(
        socket, WatchResponseType::KEY_CALLBACK_REGISTERED);
}

void TCPStoreMasterDaemon::appendHandler(int socket) {
    std::string key = tcputil::recvString(socket);
    std::vector<uint8_t> newData = tcputil::recvVector<uint8_t>(socket);
    bool newKey = true;
    auto it = tcpStore_.find(key);
    if (it != tcpStore_.end()) {
        it->second.insert(it->second.end(), newData.begin(), newData.end());
        newKey = false;
    } else {
        tcpStore_[key] = newData;
    }
    // we should not have clients waiting if we're appending, so it's all fine
    wakeupWaitingClients(key);
    // Send key update to all watching clients
    std::vector<uint8_t> oldData;
    newKey ? sendKeyUpdatesToClients(
        key, WatchResponseType::KEY_CREATED, oldData, newData)
           : sendKeyUpdatesToClients(
               key, WatchResponseType::KEY_APPENDED, oldData, newData);
}

void TCPStoreMasterDaemon::multiGetHandler(int socket) {
    SizeType nargs = 0;
    tcputil::recvBytes<SizeType>(socket, &nargs, 1);
    for (int i = 0; i < nargs; i++) {
        auto key = tcputil::recvString(socket);
        auto &data = tcpStore_.at(key);
        tcputil::sendVector<uint8_t>(socket, data, i < (nargs - 1));
    }
}

void TCPStoreMasterDaemon::multiSetHandler(int socket) {
    SizeType nargs = 0;
    tcputil::recvBytes<SizeType>(socket, &nargs, 1);
    for (int i = 0; i < nargs; i++) {
        //    (void)_; // Suppress unused variable warning
        auto key = tcputil::recvString(socket);
        auto value = tcputil::recvVector<uint8_t>(socket);
        doSet(key, value);
    }
}

bool TCPStoreMasterDaemon::checkKeys(
    const std::vector<std::string> &keys) const {
    return std::all_of(keys.begin(), keys.end(), [this](const std::string &s) {
        return tcpStore_.count(s) > 0;
    });
}

#ifdef _WIN32
void TCPStoreMasterDaemon::run() {
    std::vector<struct pollfd> fds;
    tcputil::addPollfd(fds, storeListenSocket_.handle(), POLLIN);

    // receive the queries
    bool finished = false;
    while (!finished) {
        // for (const auto i : c10::irange(sockets_.size())) {
        //     fds[i].revents = 0;
        // }
        for (auto &fd : fds) {
            fd.revents = 0;
        }
        int res;
        SYSCHECK_ERR_RETURN_NEG1(
            res = WSAPoll(fds.data(), fds.size(), checkTimeout_.count()))
        if (res == 0) {
            auto rv = WaitForSingleObject(ghStopEvent_, 0);
            if (rv != WAIT_TIMEOUT) {
                finished = true;
                break;
            }
            continue;
        }

        // TCPStore's listening socket has an event and it should now be able to
        // accept new connections.
        if (fds[0].revents != 0) {
            if (!(fds[0].revents & POLLIN)) {
                throw std::system_error(
                    ECONNABORTED,
                    std::system_category(),
                    "Unexpected poll revent on the master's listening socket: "
                        + std::to_string(fds[0].revents));
            }
            Socket socket = storeListenSocket_.accept();
            int rawSocket = socket.handle();
            sockets_.emplace_back(std::move(socket));
            tcputil::addPollfd(fds, rawSocket, POLLIN);
        }
        queryFds(fds);
    }
}
#else
void TCPStoreMasterDaemon::run() {
    std::vector<struct pollfd> fds;
    tcputil::addPollfd(fds, storeListenSocket_.handle(), POLLIN);
    // Although we haven't found any documentation or literature describing
    // this, we've seen cases that, under certain circumstances, the read end of
    // the pipe won't receive POLLHUP when the write end is closed. However,
    // under the same circumstances, writing to the pipe will guarantee POLLIN
    // to be received on the read end.
    //
    // For more reliable termination, the main thread will write a byte to the
    // pipe before closing it, and the background thread will poll for both
    // POLLIN and POLLHUP.
    tcputil::addPollfd(fds, controlPipeFd_[0], POLLIN | POLLHUP);

    // receive the queries
    bool finished = false;
    while (!finished) {
        //    for (const auto i : c10::irange(sockets_.size())) {
        //      fds[i].revents = 0;
        //    }
        for (auto &fd : fds) {
            fd.revents = 0;
        }

        SYSCHECK_ERR_RETURN_NEG1(::poll(fds.data(), fds.size(), -1));

        // TCPStore's listening socket has an event and it should now be able to
        // accept new connections.
        if (fds[0].revents != 0) {
            if (fds[0].revents ^ POLLIN) {
                throw std::system_error(
                    ECONNABORTED,
                    std::system_category(),
                    "Unexpected poll revent on the master's listening socket: "
                        + std::to_string(fds[0].revents));
            }
            Socket socket = storeListenSocket_.accept();
            int rawSocket = socket.handle();
            sockets_.emplace_back(std::move(socket));
            tcputil::addPollfd(fds, rawSocket, POLLIN);
        }

        // The pipe receives an event which tells us to shutdown the daemon
        if (fds[1].revents != 0) {
            // The main thread will write a byte to the pipe then close it
            // before joining the background thread
            if (fds[1].revents & ~(POLLIN | POLLHUP)) {
                throw std::system_error(
                    ECONNABORTED,
                    std::system_category(),
                    "Unexpected poll revent on the control pipe's reading fd: "
                        + std::to_string(fds[1].revents));
            }
            finished = true;
            break;
        }
        queryFds(fds);
    }
}
#endif

// Separate thread that is launched on all instances (including master)
// Right now only handles callbacks registered from watchKey()
class TCPStoreWorkerDaemon : public BackgroundThread {
public:
    explicit TCPStoreWorkerDaemon(Socket &&listenSocket);
    ~TCPStoreWorkerDaemon() override;
    // Set the callback to run key change
    void setCallback(std::string key, WatchKeyCallback cb);
    void waitForCallbackRegistration() {
        // Block until callback has been registered successfully
        std::unique_lock<std::mutex> callbackRegistrationLock(
            callbackRegistrationMutex_);
        callbackRegisteredCV_.wait(callbackRegistrationLock, [&] {
            return callbackRegisteredData_ || failure_;
        });
        if (!callbackRegisteredData_) {
            std::rethrow_exception(failure_);
        }

        // Reset payload for next callback
        callbackRegisteredData_ = false;
    }
    void setCallbackRegistered() {
        {
            std::unique_lock<std::mutex> callbackRegistrationLock(
                callbackRegistrationMutex_);
            callbackRegisteredData_ = true;
        }
        callbackRegisteredCV_.notify_one();
    }

private:
    void run();
    void callbackHandler(int socket);
    // List of callbacks map each watched key
    std::unordered_map<std::string, WatchKeyCallback> keyToCallbacks_{};
    std::mutex keyToCallbacksMutex_{};
    std::mutex callbackRegistrationMutex_{};
    std::condition_variable callbackRegisteredCV_{};
    bool callbackRegisteredData_ = false;
    std::exception_ptr failure_;
};

// TCPStoreListener class methods
TCPStoreWorkerDaemon::TCPStoreWorkerDaemon(Socket &&listenSocket)
    : BackgroundThread{std::move(listenSocket)} {
    // A disconnect on the callback channel must not terminate the process
    // or strand a concurrent watchKey registration.
    daemonThread_ = std::thread([this] {
        try {
            run();
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(callbackRegistrationMutex_);
                failure_ = std::current_exception();
            }
            callbackRegisteredCV_.notify_all();
        }
    });
}

TCPStoreWorkerDaemon::~TCPStoreWorkerDaemon() { dispose(); }

void TCPStoreWorkerDaemon::setCallback(std::string key,
                                       WatchKeyCallback callback) {
    const std::lock_guard<std::mutex> lock(keyToCallbacksMutex_);
    keyToCallbacks_[key] = callback;
}

// Runs all the callbacks that the worker has registered
void TCPStoreWorkerDaemon::callbackHandler(int socket) {
    auto watchResponse = tcputil::recvValue<WatchResponseType>(socket);
    if (watchResponse == WatchResponseType::KEY_CALLBACK_REGISTERED) {
        // Notify the waiting "watchKey" operation to return
        setCallbackRegistered();
        return;
    }
    std::string key = tcputil::recvString(socket);
    std::vector<uint8_t> currentValueVec = tcputil::recvVector<uint8_t>(socket);
    std::vector<uint8_t> newValueVec = tcputil::recvVector<uint8_t>(socket);
    std::optional<std::string> currentValue;
    if (watchResponse == WatchResponseType::KEY_CREATED) {
        assert(currentValueVec.empty());
        currentValue = std::nullopt;
    } else {
        currentValue
            = std::string(currentValueVec.begin(), currentValueVec.end());
    }
    std::optional<std::string> newValue;
    if (watchResponse == WatchResponseType::KEY_DELETED) {
        assert(newValueVec.empty());
        newValue = std::nullopt;
    } else {
        newValue = std::string(newValueVec.begin(), newValueVec.end());
    }
    const std::lock_guard<std::mutex> lock(keyToCallbacksMutex_);
    keyToCallbacks_.at(key)(currentValue, newValue);
}

#ifdef _WIN32
void TCPStoreWorkerDaemon::run() {
    std::vector<struct pollfd> fds;
    tcputil::addPollfd(fds, storeListenSocket_.handle(), POLLIN);

    while (true) {
        // Check control and exit early if triggered
        int res;
        SYSCHECK_ERR_RETURN_NEG1(
            res = WSAPoll(fds.data(), fds.size(), checkTimeout_.count()))
        if (res == 0) {
            auto rvPoll = WaitForSingleObject(ghStopEvent_, 0);
            if (rvPoll != WAIT_TIMEOUT) {
                break;
            }
            continue;
        }

        // if connection is closed gracefully by master, peeked data will return
        // 0
        char data;
        int ret = recv(fds[0].fd, &data, 1, MSG_PEEK);
        if (ret == SOCKET_ERROR) {
            throw std::system_error(WSAGetLastError(), std::system_category());
        }
        if (ret == 0) {
            throw std::runtime_error("TCPStore callback channel closed");
        }

        // valid request, perform callback logic
        callbackHandler(fds[0].fd);
    }
}
#else
void TCPStoreWorkerDaemon::run() {
    std::vector<struct pollfd> fds;
    // Although we haven't found any documentation or literature describing
    // this, we've seen cases that, under certain circumstances, the read end of
    // the pipe won't receive POLLHUP when the write end is closed. However,
    // under the same circumstances, writing to the pipe will guarantee POLLIN
    // to be received on the read end.
    //
    // For more reliable termination, the main thread will write a byte to the
    // pipe before closing it, and the background thread will poll for both
    // POLLIN and POLLHUP.
    tcputil::addPollfd(fds, controlPipeFd_[0], POLLIN | POLLHUP);
    tcputil::addPollfd(fds, storeListenSocket_.handle(), POLLIN);

    while (true) {
        SYSCHECK_ERR_RETURN_NEG1(::poll(fds.data(), fds.size(), -1));

        // Check control and exit early if triggered
        // The pipe receives an event which tells us to shutdown the listener
        // thread
        if (fds[0].revents != 0) {
            // The main thread will write a byte to the pipe then close it
            // before joining the background thread
            if (fds[0].revents & ~(POLLIN | POLLHUP)) {
                throw std::system_error(
                    ECONNABORTED,
                    std::system_category(),
                    "Unexpected poll revent on the control pipe's reading fd: "
                        + std::to_string(fds[0].revents));
            }
            break;
        }

        // if connection is closed gracefully by master, peeked data will return
        // 0
        char data = 0;
        int ret = recv(fds[1].fd, &data, 1, MSG_PEEK);
        if (ret < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            throw std::system_error(errno, std::system_category());
        }
        if (ret == 0) {
            throw std::runtime_error("TCPStore callback channel closed");
        }

        // valid request, perform callback logic
        callbackHandler(fds[1].fd);
    }
}
#endif

}  // namespace

// Manages the lifecycle of a server daemon.
class TCPServer {
public:
    static std::shared_ptr<TCPServer> start(const TCPStoreOptions &opts);

    std::uint16_t port() const noexcept { return port_; }

    explicit TCPServer(std::uint16_t port,
                       std::unique_ptr<TCPStoreMasterDaemon> &&daemon)
        : port_{port}, daemon_{std::move(daemon)} {}

private:
    std::uint16_t port_;
    std::unique_ptr<TCPStoreMasterDaemon> daemon_;

    // We store weak references to all TCPServers for which the caller requested
    // multi-tenancy.
    static std::unordered_map<std::uint16_t, std::weak_ptr<TCPServer>>
        cachedServers_;

    static std::mutex cache_mutex_;
};

std::unordered_map<std::uint16_t, std::weak_ptr<TCPServer>>
    TCPServer::cachedServers_{};

std::mutex TCPServer::cache_mutex_{};

std::shared_ptr<TCPServer> TCPServer::start(const TCPStoreOptions &opts) {
    auto startCore = [&opts]() {
        Socket socket = Socket::listen(opts.port);

        std::uint16_t port = socket.port();

        auto daemon = std::make_unique<TCPStoreMasterDaemon>(std::move(socket));

        return std::make_shared<TCPServer>(port, std::move(daemon));
    };

    std::shared_ptr<TCPServer> server{};

    if (opts.multiTenant) {
        std::lock_guard<std::mutex> guard{cache_mutex_};

        // If the caller is okay with a multi-tenant store, first check if we
        // already have a TCPServer running on the specified port.
        if (opts.port > 0) {
            auto pos = cachedServers_.find(opts.port);
            if (pos != cachedServers_.end()) {
                server = pos->second.lock();
                if (server != nullptr) {
                    return server;
                }

                // Looks like the TCPStore has been disposed, make sure that we
                // release the control block.
                cachedServers_.erase(pos);
            }
        }

        server = startCore();

        cachedServers_.emplace(server->port(), server);
    } else {
        server = startCore();
    }

    return server;
}

// Internal sentinel thrown by deadline-aware send/receive helpers when the
// caller's deadline expires before a complete frame was written/read. The
// connection is then mid-frame (dirty) and the RPC wrapper drops it.
class DeadlineExceeded : public std::runtime_error {
public:
    DeadlineExceeded() : std::runtime_error("TCPStore deadline exceeded") {}
};

namespace {

// Round a remaining duration up to whole milliseconds (min 1 ms) for
// SO_RCVTIMEO / SO_SNDTIMEO.
inline std::chrono::milliseconds
ceilTimeoutMs(std::chrono::steady_clock::duration remaining) {
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(remaining);
    if (std::chrono::duration_cast<std::chrono::steady_clock::duration>(ms)
        < remaining) {
        ms += std::chrono::milliseconds(1);
    }
    if (ms.count() < 1) {
        ms = std::chrono::milliseconds(1);
    }
    return ms;
}

}  // namespace

class TCPClient {
public:
    static std::unique_ptr<TCPClient> connect(const SocketAddress &addr,
                                              const TCPStoreOptions &opts);

    // Blocking write (no deadline): used by write-only RPCs.
    void sendRaw(uint8_t *data, size_t lenght) {
        tcputil::sendBytes(socket_.handle(), data, lenght);
    }

    // Deadline-aware send: sends all bytes before `deadline` when
    // hasDeadline; returns false if the deadline expired first. Throws on
    // transport error. SO_SNDTIMEO is recomputed from the remaining budget
    // before every send and restored afterwards.
    bool sendRawUntil(const uint8_t *data,
                      size_t length,
                      std::chrono::steady_clock::time_point deadline,
                      bool hasDeadline);

    std::vector<std::uint8_t> receiveBits() {
        return tcputil::recvVector<std::uint8_t>(socket_.handle());
    }

    template <typename T>
    T receiveValue() {
        return tcputil::recvValue<T>(socket_.handle());
    }

    // Deadline-aware receive: reads exactly `size` bytes before `deadline`
    // (hasDeadline=false => blocking). Returns false if the deadline expired
    // before the read completed (the stream is then mid-frame); throws on
    // EOF/transport error. SO_RCVTIMEO is recomputed from the remaining budget
    // before every recv and restored to blocking afterwards.
    bool receiveExactUntil(uint8_t *buffer,
                           size_t size,
                           std::chrono::steady_clock::time_point deadline,
                           bool hasDeadline);

    template <typename T>
    bool receiveValueUntil(T &value,
                           std::chrono::steady_clock::time_point deadline,
                           bool hasDeadline) {
        return receiveExactUntil(reinterpret_cast<uint8_t *>(&value),
                                 sizeof(T),
                                 deadline,
                                 hasDeadline);
    }

    // Reads a length-prefixed byte vector before `deadline`; false means the
    // deadline expired at/inside the header or payload (frame incomplete).
    bool receiveBitsUntil(std::vector<std::uint8_t> &out,
                          std::chrono::steady_clock::time_point deadline,
                          bool hasDeadline) {
        std::uint64_t size = 0;
        if (!receiveValueUntil(size, deadline, hasDeadline)) {
            return false;
        }
        out.resize(static_cast<size_t>(size));
        if (out.empty()) {
            return true;
        }
        return receiveExactUntil(out.data(), out.size(), deadline, hasDeadline);
    }

    void setTimeout(std::chrono::milliseconds value);
    void setSendTimeout(std::chrono::milliseconds value);

    explicit TCPClient(Socket &&socket) : socket_{std::move(socket)} {}

private:
    Socket socket_;
};

std::unique_ptr<TCPClient> TCPClient::connect(const SocketAddress &addr,
                                              const TCPStoreOptions &opts) {
    Socket socket = Socket::connect(
        addr.host, addr.port, SocketOptions{}.connect_timeout(opts.timeout));

    return std::make_unique<TCPClient>(std::move(socket));
}

void TCPClient::setTimeout(std::chrono::milliseconds value) {
    if (value.count() < 0) {
        value = std::chrono::milliseconds::zero();
    }

#ifdef _WIN32
    // Winsock expects a DWORD in milliseconds, rather than a timeval.
    DWORD timeout = static_cast<DWORD>(value.count());
#else
    struct timeval timeout = {
        .tv_sec = value.count() / 1000,
        .tv_usec = static_cast<suseconds_t>((value.count() % 1000) * 1000),
    };
#endif
    SYSCHECK_ERR_RETURN_NEG1(::setsockopt(socket_.handle(),
                                          SOL_SOCKET,
                                          SO_RCVTIMEO,
                                          reinterpret_cast<char *>(&timeout),
                                          sizeof(timeout)));
}

void TCPClient::setSendTimeout(std::chrono::milliseconds value) {
    if (value.count() < 0) {
        value = std::chrono::milliseconds::zero();
    }

#ifdef _WIN32
    DWORD timeout = static_cast<DWORD>(value.count());
#else
    struct timeval timeout = {
        .tv_sec = value.count() / 1000,
        .tv_usec = static_cast<suseconds_t>((value.count() % 1000) * 1000),
    };
#endif
    SYSCHECK_ERR_RETURN_NEG1(::setsockopt(socket_.handle(),
                                          SOL_SOCKET,
                                          SO_SNDTIMEO,
                                          reinterpret_cast<char *>(&timeout),
                                          sizeof(timeout)));
}

bool TCPClient::sendRawUntil(const uint8_t *data,
                             size_t length,
                             std::chrono::steady_clock::time_point deadline,
                             bool hasDeadline) {
    size_t sent = 0;
    auto restore = [this]() noexcept {
        try {
            setSendTimeout(std::chrono::milliseconds::zero());
        } catch (...) {
        }
    };
    int flags = 0;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    while (sent < length) {
        if (hasDeadline) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                restore();
                return false;
            }
            setSendTimeout(ceilTimeoutMs(deadline - now));
        } else {
            setSendTimeout(std::chrono::milliseconds::zero());
        }
#ifdef _WIN32
        const int n = ::send(static_cast<SOCKET>(socket_.handle()),
                             reinterpret_cast<const char *>(data + sent),
                             static_cast<int>(length - sent),
                             flags);
        if (n == SOCKET_ERROR) {
            const int err = WSAGetLastError();
            if (err == WSAETIMEDOUT || err == WSAEWOULDBLOCK) {
                if (hasDeadline
                    && std::chrono::steady_clock::now() >= deadline) {
                    restore();
                    return false;
                }
                continue;
            }
            if (err == WSAEINTR) {
                continue;
            }
            restore();
            throw std::system_error(err, std::system_category());
        }
#else
        const ssize_t n
            = ::send(socket_.handle(), data + sent, length - sent, flags);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (hasDeadline
                    && std::chrono::steady_clock::now() >= deadline) {
                    restore();
                    return false;
                }
                continue;
            }
            restore();
            throw std::system_error(errno, std::system_category());
        }
#endif
        if (n == 0) {
            restore();
            throw std::system_error(ECONNRESET, std::system_category());
        }
        sent += static_cast<size_t>(n);
    }
    restore();
    return true;
}

bool TCPClient::receiveExactUntil(
    uint8_t *buffer,
    size_t size,
    std::chrono::steady_clock::time_point deadline,
    bool hasDeadline) {
    size_t received = 0;
    auto restore = [this]() noexcept {
        try {
            setTimeout(std::chrono::milliseconds::zero());
        } catch (...) {
        }
    };
    while (received < size) {
        if (hasDeadline) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                restore();
                return false;
            }
            setTimeout(ceilTimeoutMs(deadline - now));
        } else {
            setTimeout(std::chrono::milliseconds::zero());
        }
#ifdef _WIN32
        const int n = ::recv(static_cast<SOCKET>(socket_.handle()),
                             reinterpret_cast<char *>(buffer + received),
                             static_cast<int>(size - received),
                             0);
        if (n == SOCKET_ERROR) {
            const int err = WSAGetLastError();
            if (err == WSAETIMEDOUT || err == WSAEWOULDBLOCK) {
                if (hasDeadline
                    && std::chrono::steady_clock::now() >= deadline) {
                    restore();
                    return false;
                }
                continue;
            }
            if (err == WSAEINTR) {
                continue;
            }
            restore();
            throw std::system_error(err, std::system_category());
        }
#else
        const ssize_t n
            = ::recv(socket_.handle(), buffer + received, size - received, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (hasDeadline
                    && std::chrono::steady_clock::now() >= deadline) {
                    restore();
                    return false;
                }
                continue;
            }
            restore();
            throw std::system_error(errno, std::system_category());
        }
#endif
        if (n == 0) {
            restore();
            throw std::system_error(ECONNRESET, std::system_category());
        }
        received += static_cast<size_t>(n);
    }
    restore();
    return true;
}

class TCPCallbackClient {
public:
    static std::unique_ptr<TCPCallbackClient>
    connect(const SocketAddress &addr, const TCPStoreOptions &opts);

    void setCallback(const std::string &key, WatchKeyCallback callback);

    explicit TCPCallbackClient(int rawSocket,
                               std::unique_ptr<TCPStoreWorkerDaemon> &&daemon)
        : rawSocket_{rawSocket}, daemon_{std::move(daemon)} {}

private:
    int rawSocket_;
    std::unique_ptr<TCPStoreWorkerDaemon> daemon_;
    std::mutex mutex_;
};

std::unique_ptr<TCPCallbackClient>
TCPCallbackClient::connect(const SocketAddress &addr,
                           const TCPStoreOptions &opts) {
    Socket socket = Socket::connect(
        addr.host, addr.port, SocketOptions{}.connect_timeout(opts.timeout));

    int rawSocket = socket.handle();

    auto daemon = std::make_unique<TCPStoreWorkerDaemon>(std::move(socket));

    return std::make_unique<TCPCallbackClient>(rawSocket, std::move(daemon));
}

void TCPCallbackClient::setCallback(const std::string &key,
                                    WatchKeyCallback callback) {
    std::lock_guard<std::mutex> guard{mutex_};

    daemon_->setCallback(key, callback);

    tcputil::sendValue<QueryType>(rawSocket_, QueryType::WATCH_KEY);

    tcputil::sendString(rawSocket_, key);

    daemon_->waitForCallbackRegistration();
}

class SendBuffer {
    // ethernet mtu 1500 - 40 (ip v6 header) - 20 (tcp header)
    const size_t FLUSH_WATERMARK = 1440;
    std::vector<uint8_t> buffer;
    detail::TCPClient &client;
    std::chrono::steady_clock::time_point deadline_{};
    bool hasDeadline_{false};

    void maybeFlush() {
        if (buffer.size() >= FLUSH_WATERMARK) {
            flush();
        }
    }

public:
    SendBuffer(detail::TCPClient &client,
               detail::QueryType cmd,
               std::chrono::steady_clock::time_point deadline = {},
               bool hasDeadline = false)
        : client(client), deadline_(deadline), hasDeadline_(hasDeadline) {
        buffer.reserve(32);  // enough for most commands
        buffer.push_back((uint8_t) cmd);
    }

    void appendString(const std::string &str) {
        appendValue<uint64_t>(str.size());
        buffer.insert(buffer.end(), str.begin(), str.end());
        maybeFlush();
    }

    void appendBytes(const std::vector<uint8_t> &vec) {
        appendValue<uint64_t>(vec.size());
        buffer.insert(buffer.end(), vec.begin(), vec.end());
        maybeFlush();
    }

    template <typename T>
    void appendValue(T value) {
        uint8_t *begin = reinterpret_cast<uint8_t *>(&value);
        buffer.insert(buffer.end(), begin, begin + sizeof(T));
        maybeFlush();
    }

    void flush() {
        if (buffer.size() > 0) {
            if (!client.sendRawUntil(
                    buffer.data(), buffer.size(), deadline_, hasDeadline_)) {
                throw detail::DeadlineExceeded();
            }
            buffer.clear();
        }
    }
};

}  // namespace detail

using detail::Socket;

namespace {

// Transport errors (and a reconnect attempt bounded by a short slice, not by
// the caller's wait deadline) must not be misclassified as a deadline expiry.
// Keep the diagnosis but avoid the exact "timed out" marker used only by
// doWait's own deadline expiry.
std::string sanitizeNonDeadlineError(std::string message) {
    const std::string marker = "timed out";
    for (std::size_t pos = message.find(marker); pos != std::string::npos;
         pos = message.find(marker, pos + 1)) {
        message.replace(pos, marker.size(), "timeout");
    }
    return message;
}

// Non-timeout control error for a deadline-expired RPC whose connection was
// reset (a late/partial response must never be read by a later RPC).
std::string deadlineExceededMessage(const char *rpc,
                                    std::chrono::milliseconds budget) {
    return std::string("TCPStore ") + rpc + " deadline exceeded after "
           + std::to_string(budget.count())
           + " ms; the connection was reset and must not be reused";
}

// Lock-wait expiry must not touch the connection: another thread still owns
// it (and may be mid-frame).
std::string deadlineExceededLockMessage(const char *rpc,
                                        std::chrono::milliseconds budget) {
    return std::string("TCPStore ") + rpc + " deadline exceeded after "
           + std::to_string(budget.count())
           + " ms while waiting for an in-progress store operation; the "
             "connection was not modified";
}

std::string waitTimeoutMessage(const std::vector<std::string> &keys,
                               std::chrono::milliseconds budget) {
    std::string message = "TCPStore wait timed out after "
                          + std::to_string(budget.count()) + " ms waiting for "
                          + std::to_string(keys.size()) + " key(s)";
    if (!keys.empty()) {
        message += " (first key: '" + keys.front() + "')";
    }
    return message;
}

}  // namespace

std::chrono::milliseconds TCPStore::defaultReceiveTimeout() const {
    constexpr auto kDefaultReceiveTimeout = std::chrono::milliseconds(1000);
    if (timeout_ != kNoTimeout && timeout_.count() > 0
        && timeout_ < kDefaultReceiveTimeout) {
        return timeout_;
    }
    return kDefaultReceiveTimeout;
}

std::unique_lock<std::timed_mutex>
TCPStore::lockBefore(Clock::time_point deadline, bool hasDeadline) {
    std::unique_lock<std::timed_mutex> lock(activeOpLock_, std::defer_lock);
    if (hasDeadline) {
        (void) lock.try_lock_until(deadline);
    } else {
        lock.lock();
    }
    return lock;
}

template <typename Fn>
auto TCPStore::runBoundedRpc(const char *rpc,
                             Clock::time_point deadline,
                             bool hasDeadline,
                             std::chrono::milliseconds budgetMs,
                             Fn &&readResponse) -> decltype(readResponse()) {
    try {
        auto result = readResponse();
        if (!hasDeadline || Clock::now() < deadline) {
            return result;
        }
    } catch (const detail::DeadlineExceeded &) {
        dropClientConnection();
        throw std::runtime_error(deadlineExceededMessage(rpc, budgetMs));
    } catch (const std::exception &e) {
        // Transport error / EOF / protocol error: the connection is unusable
        // (or mid-frame); drop it so no later RPC can read a stale response.
        dropClientConnection();
        throw std::runtime_error(sanitizeNonDeadlineError(
            std::string("TCPStore ") + rpc
            + " failed to receive response: " + e.what()));
    }
    // The response completed at/after the caller's deadline: never return
    // success after the deadline.
    dropClientConnection();
    throw std::runtime_error(deadlineExceededMessage(rpc, budgetMs));
}

// TCPStore class methods
TCPStore::TCPStore(const std::string &masterAddr,
                   std::uint16_t masterPort,
                   std::optional<int> numWorkers,
                   bool isServer,
                   const std::chrono::milliseconds &timeout,
                   bool waitWorkers)
    : TCPStore{masterAddr,
               TCPStoreOptions{masterPort,
                               isServer,
                               numWorkers
                                   ? std::optional<std::size_t>(*numWorkers)
                                   : std::nullopt,
                               waitWorkers,
                               timeout}} {}

TCPStore::TCPStore(std::string host, const TCPStoreOptions &opts)
    : timeout_{opts.timeout}, addr_{std::move(host)}, numWorkers_{
                                                          opts.numWorkers} {
    Socket::initialize();

    if (opts.isServer) {
        server_ = detail::TCPServer::start(opts);

        addr_.port = server_->port();
    } else {
        addr_.port = opts.port;
    }

    client_ = detail::TCPClient::connect(addr_, opts);

    if (opts.waitWorkers) {
        waitForWorkers();
    }

    callbackClient_ = detail::TCPCallbackClient::connect(addr_, opts);
}

TCPStore::~TCPStore() = default;

void TCPStore::waitForWorkers() {
    if (numWorkers_ == std::nullopt) {
        return;
    }

    {
        const auto budget = defaultReceiveTimeout();
        const auto deadline = Clock::now() + budget;
        auto lock = lockBefore(deadline, true);
        if (!lock.owns_lock()) {
            throw std::runtime_error(
                deadlineExceededLockMessage("ADD", budget));
        }
        incrementValueBy(initKey_, 1, deadline, budget);
    }

    // Let server block until all workers have completed, this ensures that
    // the server daemon thread is always running until the very end
    if (server_) {
        const auto start = std::chrono::steady_clock::now();
        while (true) {
            const bool hasWaitDeadline
                = timeout_ != kNoTimeout && timeout_.count() > 0;
            const auto waitBudget
                = hasWaitDeadline ? timeout_ : std::chrono::milliseconds(0);
            const auto waitDeadline = Clock::now() + waitBudget;
            std::vector<uint8_t> value;
            {
                auto lock = lockBefore(waitDeadline, hasWaitDeadline);
                if (!lock.owns_lock()) {
                    throw std::runtime_error(
                        waitTimeoutMessage({initKey_}, waitBudget));
                }
                doWait({initKey_},
                       waitDeadline,
                       hasWaitDeadline,
                       waitBudget,
                       true,
                       "wait",
                       lock);
                const auto recvBudget = defaultReceiveTimeout();
                const auto recvDeadline = Clock::now() + recvBudget;
                value = getTCPWithin(initKey_, recvDeadline, true, recvBudget);
            }
            auto buf = reinterpret_cast<const char *>(value.data());
            auto len = value.size();
            int numWorkersCompleted = std::stoi(std::string(buf, len));
            if (numWorkersCompleted >= static_cast<int>(*numWorkers_)) {
                break;
            }
            const auto elapsed
                = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - start);
            if (timeout_ != kNoTimeout && elapsed > timeout_) {
                break;
            }
            /* sleep override */
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
}

void TCPStore::setTCP(const std::string &key,
                      const std::vector<uint8_t> &data) {
    setTCP(key, data, defaultReceiveTimeout());
}

void TCPStore::setTCP(const std::string &key,
                      const std::vector<uint8_t> &data,
                      const std::chrono::milliseconds &timeout) {
    const auto budget
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    // R4 Q05: ONE total deadline covers the activeOpLock_ wait, the complete
    // SET frame send and the final now < deadline check. SET has no response.
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        // Another thread owns the connection: do not touch it.
        throw std::runtime_error(deadlineExceededLockMessage("SET", budget));
    }
    try {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buffer(
            client, detail::QueryType::SET, deadline, true);
        buffer.appendString(keyPrefix_ + key);
        buffer.appendBytes(data);
        buffer.flush();
        if (Clock::now() < deadline) {
            return;
        }
    } catch (const detail::DeadlineExceeded &) {
        // The send expired mid-frame (or before it started): the connection is
        // dirty and must not be reused.
        dropClientConnection();
        throw std::runtime_error(deadlineExceededMessage("SET", budget));
    } catch (const std::exception &e) {
        // Transport/protocol error while sending (possibly mid-frame): drop
        // the dirty connection so a later RPC can never reuse it.
        dropClientConnection();
        throw std::runtime_error(sanitizeNonDeadlineError(
            std::string("TCPStore SET failed to send request: ") + e.what()));
    }
    // The complete frame was sent only at/after the total deadline: never
    // report success after it; the connection is dropped because the peer may
    // already be processing the write.
    dropClientConnection();
    throw std::runtime_error(deadlineExceededMessage("SET", budget));
}

std::vector<uint8_t>
TCPStore::compareSet(const std::string &key,
                     const std::vector<uint8_t> &expectedValue,
                     const std::vector<uint8_t> &desiredValue) {
    return compareSet(
        key, expectedValue, desiredValue, defaultReceiveTimeout());
}

std::vector<uint8_t>
TCPStore::compareSet(const std::string &key,
                     const std::vector<uint8_t> &expectedValue,
                     const std::vector<uint8_t> &desiredValue,
                     const std::chrono::milliseconds &timeout) {
    const auto budget
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        throw std::runtime_error(
            deadlineExceededLockMessage("COMPARE_SET", budget));
    }
    return runBoundedRpc("COMPARE_SET", deadline, true, budget, [&]() {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buffer(
            client, detail::QueryType::COMPARE_SET, deadline, true);
        buffer.appendString(keyPrefix_ + key);
        buffer.appendBytes(expectedValue);
        buffer.appendBytes(desiredValue);
        buffer.flush();
        std::vector<std::uint8_t> result;
        if (!client.receiveBitsUntil(result, deadline, true)) {
            throw detail::DeadlineExceeded();
        }
        return result;
    });
}

std::vector<uint8_t> TCPStore::getTCP(const std::string &key) {
    const auto prefixed = keyPrefix_ + key;
    const bool hasWaitDeadline = timeout_ != kNoTimeout && timeout_.count() > 0;
    const auto waitBudget
        = hasWaitDeadline ? timeout_ : std::chrono::milliseconds(0);
    const auto waitDeadline = Clock::now() + waitBudget;
    auto lock = lockBefore(waitDeadline, hasWaitDeadline);
    if (!lock.owns_lock()) {
        throw std::runtime_error(waitTimeoutMessage({prefixed}, waitBudget));
    }
    doWait({prefixed},
           waitDeadline,
           hasWaitDeadline,
           waitBudget,
           true,
           "wait",
           lock);
    // Default GET: the key-appearance wait uses the store timeout above; the
    // response receive has its own default bound min(timeout_, 1 s).
    const auto recvBudget = defaultReceiveTimeout();
    const auto recvDeadline = Clock::now() + recvBudget;
    return getTCPWithin(prefixed, recvDeadline, true, recvBudget);
}

std::vector<uint8_t>
TCPStore::getTCP(const std::string &key,
                 const std::chrono::milliseconds &timeout) {
    const auto prefixed = keyPrefix_ + key;
    const auto budget
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    // Explicit timeout_ms is ONE total deadline covering the lock wait, the
    // key-appearance wait and the GET send/length/payload reads.
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        throw std::runtime_error(deadlineExceededLockMessage("GET", budget));
    }
    doWait({prefixed}, deadline, true, budget, false, "GET", lock);
    return getTCPWithin(prefixed, deadline, true, budget);
}

std::vector<uint8_t>
TCPStore::getTCPWithin(const std::string &prefixedKey,
                       Clock::time_point deadline,
                       bool hasDeadline,
                       std::chrono::milliseconds budgetMs) {
    return runBoundedRpc("GET", deadline, hasDeadline, budgetMs, [&]() {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buffer(
            client, detail::QueryType::GET, deadline, hasDeadline);
        buffer.appendString(prefixedKey);
        buffer.flush();
        std::vector<std::uint8_t> result;
        if (!client.receiveBitsUntil(result, deadline, hasDeadline)) {
            throw detail::DeadlineExceeded();
        }
        return result;
    });
}

std::vector<uint8_t> TCPStore::getRecovered(const std::string &key) {
    return getRecovered(key, defaultReceiveTimeout());
}

std::vector<uint8_t>
TCPStore::getRecovered(const std::string &key,
                       const std::chrono::milliseconds &timeout) {
    // R4 Q01: read-only recovery of a decision record after an earlier RPC
    // lost its response. This never uses (or trusts) the existing main
    // connection: it connects a FRESH control TCPClient to the same host/port
    // and sends one plain GET for the exact store key (which includes the
    // session nonce/attempt token on the Python side). It does not call
    // waitForWorkers, never touches init/, never re-registers a worker and
    // never replays a write. External freshness is per-connection: a late or
    // partial response on the old socket can never be consumed here.
    const auto prefixed = keyPrefix_ + key;
    const auto budget
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    // ONE total deadline covers the activeOpLock_ wait, every fresh connect,
    // each GET send and length/payload receive, and the final now < deadline
    // check. Missing keys / transient connect or transport failures are
    // retried on new fresh connections only while this deadline remains.
    const auto deadline = Clock::now() + budget;

    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        // Another thread still owns the main connection (and may be
        // mid-frame): never touch it.
        throw std::runtime_error(
            deadlineExceededLockMessage("GET_RECOVERED", budget));
    }

    constexpr auto kRetryInterval = std::chrono::milliseconds(5);
    std::unique_ptr<detail::TCPClient> fresh;

    auto remainingUntilDeadline = [&deadline]() -> std::chrono::milliseconds {
        const auto now = Clock::now();
        if (now >= deadline) {
            return std::chrono::milliseconds(1);
        }
        const auto remaining
            = std::chrono::duration_cast<std::chrono::milliseconds>(deadline
                                                                    - now);
        return std::chrono::milliseconds(
            remaining.count() > 0 ? remaining.count() : 1);
    };

    // Every failure after the lock was acquired leaves the store unusable:
    // close the fresh connection, drop the (possibly already dropped) main
    // connection, and throw a non-timeout RuntimeError (no lowercase
    // "timed out"). Never return partial/late bytes.
    auto fail = [&](bool expired, const std::string &detail) -> void {
        fresh.reset();
        client_.reset();
        if (expired) {
            std::string message
                = deadlineExceededMessage("GET_RECOVERED", budget);
            if (!detail.empty()) {
                message += "; last error: " + sanitizeNonDeadlineError(detail);
            }
            throw std::runtime_error(message);
        }
        throw std::runtime_error(sanitizeNonDeadlineError(
            std::string("TCPStore GET_RECOVERED failed: ") + detail));
    };

    while (true) {
        if (Clock::now() >= deadline) {
            fail(true, std::string());
        }

        if (!fresh) {
            // Fresh independent connection; its connect timeout is bounded by
            // the remaining total budget (never the store's 300 s default).
            TCPStoreOptions connectOpts;
            connectOpts.port = addr_.port;
            connectOpts.timeout = remainingUntilDeadline();
            try {
                fresh = detail::TCPClient::connect(addr_, connectOpts);
            } catch (const std::exception &e) {
                fresh.reset();
                if (Clock::now() >= deadline) {
                    fail(true, e.what());
                }
                // The peer may still come back within the remaining budget:
                // retry a fresh connect after a short, deadline-capped sleep.
                std::this_thread::sleep_for(
                    std::min(kRetryInterval, remainingUntilDeadline()));
                continue;
            }
        }

        bool expired = false;
        bool retry = false;
        std::vector<uint8_t> result;
        std::string detail;
        try {
            detail::SendBuffer buffer(
                *fresh, detail::QueryType::GET, deadline, true);
            buffer.appendString(prefixed);
            buffer.flush();
            if (!fresh->receiveBitsUntil(result, deadline, true)) {
                // The total deadline expired in the length header or payload:
                // the fresh connection is mid-frame/dirty and must be closed.
                expired = true;
            }
        } catch (const detail::DeadlineExceeded &e) {
            detail = e.what();
            expired = true;
        } catch (const std::exception &e) {
            // EOF (e.g. GET for a missing key: the server aborts the request
            // and closes the connection) or a transport error. Close this
            // fresh connection; nothing sent on it can leak into a retry.
            detail = e.what();
            retry = true;
        }

        if (expired || Clock::now() >= deadline) {
            // Never report success at/after the total deadline.
            fail(true, detail);
        }
        if (retry) {
            fresh.reset();
            // A missing key (or a peer that keeps dropping the fresh
            // connection) may wait until the deadline and then fail boundedly.
            std::this_thread::sleep_for(
                std::min(kRetryInterval, remainingUntilDeadline()));
            continue;
        }

        // Complete GET response before the deadline: install the fresh clean
        // connection as the main one so subsequent reads/aborts work. The old
        // main connection (possibly dirty) is discarded by the assignment.
        client_ = std::move(fresh);
        return result;
    }
}

int64_t TCPStore::add(const std::string &key, int64_t value) {
    const auto budget = defaultReceiveTimeout();
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        throw std::runtime_error(deadlineExceededLockMessage("ADD", budget));
    }
    return incrementValueBy(keyPrefix_ + key, value, deadline, budget);
}

bool TCPStore::deleteKey(const std::string &key) {
    return deleteKey(key, defaultReceiveTimeout());
}

bool TCPStore::deleteKey(const std::string &key,
                         const std::chrono::milliseconds &timeout) {
    const auto budget
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        throw std::runtime_error(
            deadlineExceededLockMessage("DELETE_KEY", budget));
    }
    auto numDeleted
        = runBoundedRpc("DELETE_KEY", deadline, true, budget, [&]() {
              detail::TCPClient &client = requireClient();
              detail::SendBuffer buffer(
                  client, detail::QueryType::DELETE_KEY, deadline, true);
              buffer.appendString(keyPrefix_ + key);
              buffer.flush();
              std::int64_t result = 0;
              if (!client.receiveValueUntil(result, deadline, true)) {
                  throw detail::DeadlineExceeded();
              }
              return result;
          });
    return numDeleted == 1;
}

int64_t TCPStore::deletePrefix(const std::string &prefix) {
    return deletePrefix(prefix, defaultReceiveTimeout());
}

int64_t TCPStore::deletePrefix(const std::string &prefix,
                               const std::chrono::milliseconds &timeout) {
    const auto budget
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        throw std::runtime_error(
            deadlineExceededLockMessage("DELETE_PREFIX", budget));
    }
    return runBoundedRpc("DELETE_PREFIX", deadline, true, budget, [&]() {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buffer(
            client, detail::QueryType::DELETE_PREFIX, deadline, true);
        buffer.appendString(keyPrefix_ + prefix);
        buffer.flush();
        std::int64_t result = 0;
        if (!client.receiveValueUntil(result, deadline, true)) {
            throw detail::DeadlineExceeded();
        }
        return result;
    });
}

void TCPStore::watchKey(const std::string &key, WatchKeyCallback callback) {
    const std::lock_guard<std::timed_mutex> lock(activeOpLock_);
    callbackClient_->setCallback(keyPrefix_ + key, callback);
}

int64_t TCPStore::incrementValueBy(const std::string &key,
                                   int64_t delta,
                                   Clock::time_point deadline,
                                   std::chrono::milliseconds budgetMs) {
    return runBoundedRpc("ADD", deadline, true, budgetMs, [&]() {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buff(client, detail::QueryType::ADD, deadline, true);
        buff.appendString(key);
        buff.appendValue<std::int64_t>(delta);
        buff.flush();
        std::int64_t result = 0;
        if (!client.receiveValueUntil(result, deadline, true)) {
            throw detail::DeadlineExceeded();
        }
        return result;
    });
}

int64_t TCPStore::getNumKeys() {
    const auto budget = defaultReceiveTimeout();
    const auto deadline = Clock::now() + budget;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        throw std::runtime_error(
            deadlineExceededLockMessage("GETNUMKEYS", budget));
    }
    return runBoundedRpc("GETNUMKEYS", deadline, true, budget, [&]() {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buffer(
            client, detail::QueryType::GETNUMKEYS, deadline, true);
        buffer.flush();
        std::int64_t result = 0;
        if (!client.receiveValueUntil(result, deadline, true)) {
            throw detail::DeadlineExceeded();
        }
        return result;
    });
}

detail::TCPClient &TCPStore::requireClient() {
    if (!client_) {
        throw std::runtime_error(
            "TCPStore connection is unavailable: it was closed after an "
            "earlier "
            "protocol/transport failure; create a new TCPStore to continue");
    }
    return *client_;
}

void TCPStore::dropClientConnection() {
    // Closing the socket discards any unread bytes, so a late or partial
    // response can never be consumed by a later request.
    client_.reset();
}

void TCPStore::reconnectClient(std::chrono::milliseconds connectTimeout) {
    // Caller holds activeOpLock_. Drop the dirty connection first; if the
    // connect below throws, client_ stays null and later operations fail with
    // requireClient()'s non-timeout error instead of touching a dirty socket.
    client_.reset();
    TCPStoreOptions connectOpts;
    connectOpts.port = addr_.port;
    connectOpts.timeout = connectTimeout;
    client_ = detail::TCPClient::connect(addr_, connectOpts);
}

bool TCPStore::check(const std::vector<std::string> &keys) {
    // Default bound for callers that do not pass an explicit budget: never
    // wait for a stalled peer longer than min(timeout_, 1000 ms) -- including
    // the lock wait and every segment of the CHECK.
    return check(keys, defaultReceiveTimeout());
}

bool TCPStore::check(const std::vector<std::string> &keys,
                     const std::chrono::milliseconds &timeout) {
    std::vector<std::string> prefixedKeys{};
    prefixedKeys.reserve(keys.size());
    for (const std::string &key : keys) {
        prefixedKeys.emplace_back(keyPrefix_ + key);
    }

    // A zero/negative budget still issues one bounded probe (1 ms) rather than
    // behaving like an infinite wait.
    const auto bound
        = timeout.count() > 0 ? timeout : std::chrono::milliseconds(1);
    // ONE total deadline covers the activeOpLock_ wait, the CHECK send and the
    // response receive, plus the final verification below.
    const auto deadline = Clock::now() + bound;
    auto lock = lockBefore(deadline, true);
    if (!lock.owns_lock()) {
        // Another thread owns the connection: do not touch it.
        throw std::runtime_error(deadlineExceededLockMessage("CHECK", bound));
    }
    const CheckStatus status = doCheckPrefixed(prefixedKeys, deadline);
    if (status == CheckStatus::Ready || status == CheckStatus::NotReady) {
        if (Clock::now() >= deadline) {
            // A complete response arrived only at/after the total deadline:
            // never return success after it.
            dropClientConnection();
            throw std::runtime_error(deadlineExceededMessage("CHECK", bound));
        }
        return status == CheckStatus::Ready;
    }

    // The CHECK response was incomplete when the total deadline expired. A
    // late response may still be on the wire: close the connection and mark it
    // unusable rather than risk reading that response in a later operation.
    dropClientConnection();
    throw std::runtime_error(
        "TCPStore CHECK response timeout after " + std::to_string(bound.count())
        + " ms; the connection was reset and must not be reused");
}

TCPStore::CheckStatus
TCPStore::doCheckPrefixed(const std::vector<std::string> &prefixedKeys,
                          Clock::time_point sliceDeadline) {
    // Caller holds activeOpLock_. CHECK is a strict request/response exchange
    // that registers no server-side waiter, so no asynchronous response is
    // left behind (unlike WAIT, whose STOP_WAITING reply has no request id).
    detail::TCPClient &client = requireClient();

    detail::CheckResponseType response{};
    bool received = false;
    try {
        // Appending a key can flush a partial frame at the watermark.
        detail::SendBuffer buffer(
            client, detail::QueryType::CHECK, sliceDeadline, true);
        buffer.appendValue(static_cast<std::uint64_t>(prefixedKeys.size()));
        for (const std::string &key : prefixedKeys) {
            buffer.appendString(key);
        }
        buffer.flush();
        received = client.receiveValueUntil(response, sliceDeadline, true);
    } catch (const detail::DeadlineExceeded &) {
        return CheckStatus::ResponseTimeout;
    } catch (const std::exception &e) {
        // Transport error, EOF or a malformed frame: the connection is
        // unusable. Drop it so a later request cannot read a stale response;
        // never report this as the caller's deadline expiring.
        dropClientConnection();
        throw std::runtime_error(sanitizeNonDeadlineError(
            std::string("TCPStore failed to receive CHECK response: ")
            + e.what()));
    }
    if (!received) {
        // Slice deadline expired with an incomplete response (or the send
        // itself hit the deadline): dirty connection, caller drops/retries.
        return CheckStatus::ResponseTimeout;
    }
    if (response == detail::CheckResponseType::READY) {
        return CheckStatus::Ready;
    }
    if (response == detail::CheckResponseType::NOT_READY) {
        return CheckStatus::NotReady;
    }
    dropClientConnection();
    throw std::runtime_error(
        "TCPStore CHECK protocol error: ready or not_ready response expected");
}

void TCPStore::wait(const std::vector<std::string> &keys) {
    wait(keys, timeout_);
}

void TCPStore::wait(const std::vector<std::string> &keys,
                    const std::chrono::milliseconds &timeout) {
    std::vector<std::string> prefixedKeys{};
    prefixedKeys.reserve(keys.size());
    for (const std::string &key : keys) {
        prefixedKeys.emplace_back(keyPrefix_ + key);
    }

    // ONE total deadline for the whole wait(): lock wait + CHECK polling.
    const bool hasDeadline = timeout != kNoTimeout;
    const auto deadline = Clock::now() + timeout;
    auto lock = lockBefore(deadline, hasDeadline);
    if (!lock.owns_lock()) {
        throw std::runtime_error(waitTimeoutMessage(prefixedKeys, timeout));
    }
    doWait(prefixedKeys, deadline, hasDeadline, timeout, true, "wait", lock);
}

void TCPStore::doWait(std::vector<std::string> keys,
                      Clock::time_point deadline,
                      bool hasDeadline,
                      std::chrono::milliseconds budgetMs,
                      bool waitStyle,
                      const char *rpc,
                      std::unique_lock<std::timed_mutex> &lock) {
    // R03: bounded waits must not use the WAIT request. WAIT registers a
    // server-side waiter and its STOP_WAITING reply is not correlated with a
    // request id; a client that times out first leaves that late reply on the
    // connection, where the next wait/get consumes it as its own response.
    //
    // Poll with CHECK instead: a synchronous request/response that registers
    // no waiter. Every CHECK receive is bounded (min(remaining, 100 ms)): the
    // peer may be alive but stalled, so no in-flight CHECK may outlive the
    // caller's deadline. If a CHECK response times out, the connection is
    // dirty (a late response may still arrive): close it immediately and never
    // reuse it. If the overall deadline has not expired, reconnect and keep
    // polling; when it expires throw "timed out" (never success). A normal
    // between-checks deadline expiry leaves the healthy connection untouched.
    //
    // R4 Q05: after each COMPLETE CHECK request/response the connection lock
    // is released before sleeping for the next poll and reacquired (bounded by
    // `deadline`) before the next CHECK, so same-store writers can interleave
    // with a long/infinite wait. The lock is NEVER released mid-frame: every
    // send/receive stays inside the locked section.
    constexpr auto kPollInterval = std::chrono::milliseconds(5);
    constexpr auto kCheckSlice = std::chrono::milliseconds(100);
    constexpr auto kReconnectTimeout = std::chrono::milliseconds(100);

    auto throwWaitTimeout = [&keys, budgetMs]() -> void {
        throw std::runtime_error(waitTimeoutMessage(keys, budgetMs));
    };

    // Reacquire activeOpLock_ after a between-polls sleep. First a
    // non-blocking attempt: if the total deadline expired during the sleep
    // this still lets the caller safely inspect/drop its own connection when
    // no other thread owns it. Otherwise wait only as long as the remaining
    // total deadline allows. Returns false when the lock could not be
    // acquired (another thread owns the connection): callers must then not
    // touch client_.
    auto reacquire = [&]() -> bool {
        if (lock.try_lock()) {
            return true;
        }
        if (hasDeadline && Clock::now() >= deadline) {
            return false;
        }
        lock = lockBefore(deadline, hasDeadline);
        return lock.owns_lock();
    };

    while (true) {
        if (hasDeadline && Clock::now() >= deadline) {
            if (waitStyle) {
                throwWaitTimeout();
            }
            // Explicit-timeout caller (get/get_bytes): a deadline expiry marks
            // the connection unusable.
            dropClientConnection();
            throw std::runtime_error(deadlineExceededMessage(rpc, budgetMs));
        }

        std::chrono::milliseconds slice = kCheckSlice;
        if (hasDeadline) {
            const auto remaining
                = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - Clock::now());
            if (remaining < slice) {
                slice = std::chrono::milliseconds(
                    remaining.count() > 0 ? remaining.count() : 1);
            }
        }
        Clock::time_point sliceDeadline = Clock::now() + slice;
        if (hasDeadline && sliceDeadline > deadline) {
            sliceDeadline = deadline;
        }

        const CheckStatus status = doCheckPrefixed(keys, sliceDeadline);
        if (status == CheckStatus::Ready) {
            if (hasDeadline && Clock::now() >= deadline) {
                // Never report success after the caller's deadline.
                if (waitStyle) {
                    dropClientConnection();
                    try {
                        reconnectClient(kReconnectTimeout);
                    } catch (...) {
                    }
                    throwWaitTimeout();
                }
                dropClientConnection();
                throw std::runtime_error(
                    deadlineExceededMessage(rpc, budgetMs));
            }
            return;
        }

        if (status == CheckStatus::NotReady) {
            if (!hasDeadline) {
                // timeout == kNoTimeout: keep polling until all keys exist.
                // Release the connection between COMPLETE CHECK polls so
                // writers on the same store can interleave, then reacquire
                // (blocking) before the next CHECK.
                lock.unlock();
                std::this_thread::sleep_for(kPollInterval);
                lock = lockBefore(deadline, false);
                continue;
            }
            const Clock::time_point now = Clock::now();
            if (now >= deadline) {
                if (waitStyle) {
                    // Healthy connection between checks: leave it untouched.
                    throwWaitTimeout();
                }
                dropClientConnection();
                throw std::runtime_error(
                    deadlineExceededMessage(rpc, budgetMs));
            }
            const auto remaining
                = std::chrono::duration_cast<std::chrono::milliseconds>(deadline
                                                                        - now);
            // Sleep the poll interval, but never sleep past the deadline.
            const auto sleepFor
                = remaining < kPollInterval ? std::chrono::milliseconds(
                      remaining.count() > 0 ? remaining.count() : 1)
                                            : kPollInterval;
            // R4 Q05: a complete NOT_READY response is on the wire: release
            // the lock before sleeping so same-store writers can proceed.
            lock.unlock();
            std::this_thread::sleep_for(sleepFor);
            if (!reacquire()) {
                // Deadline expired while another thread held the connection:
                // never touch that thread's connection. For explicit-timeout
                // callers this is a lock-wait expiry, not a dirty response.
                if (waitStyle) {
                    throwWaitTimeout();
                }
                throw std::runtime_error(
                    deadlineExceededLockMessage(rpc, budgetMs));
            }
            continue;
        }

        // CheckStatus::ResponseTimeout: a CHECK response may still arrive on
        // this connection. Close it now so no later request can read it.
        dropClientConnection();
        const bool expired = hasDeadline && Clock::now() >= deadline;
        if (expired) {
            if (waitStyle) {
                // Leave a clean connection behind when possible (best effort,
                // bounded); failure leaves the store unusable, never dirty.
                try {
                    reconnectClient(kReconnectTimeout);
                } catch (...) {
                }
                throwWaitTimeout();
            }
            throw std::runtime_error(deadlineExceededMessage(rpc, budgetMs));
        }

        // Overall budget remains: reconnect and keep polling. A peer that
        // stays stalled keeps hitting the per-CHECK slice until the overall
        // deadline above expires.
        std::chrono::milliseconds connectBound = kReconnectTimeout;
        if (hasDeadline) {
            const auto remaining
                = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - Clock::now());
            if (remaining < connectBound) {
                connectBound = std::chrono::milliseconds(
                    remaining.count() > 0 ? remaining.count() : 1);
            }
        }
        try {
            reconnectClient(connectBound);
        } catch (const std::exception &e) {
            if (hasDeadline && Clock::now() >= deadline) {
                if (waitStyle) {
                    throwWaitTimeout();
                }
                throw std::runtime_error(
                    deadlineExceededMessage(rpc, budgetMs));
            }
            throw std::runtime_error(sanitizeNonDeadlineError(
                std::string("TCPStore CHECK response timeout; failed to "
                            "reconnect: ")
                + e.what()));
        }
    }
}

void TCPStore::append(const std::string &key,
                      const std::vector<uint8_t> &data) {
    const std::lock_guard<std::timed_mutex> lock(activeOpLock_);
    detail::TCPClient &client = requireClient();
    detail::SendBuffer buffer(client, detail::QueryType::APPEND);
    buffer.appendString(keyPrefix_ + key);
    buffer.appendBytes(data);
    buffer.flush();
}

std::vector<std::vector<uint8_t>>
TCPStore::multiGet(const std::vector<std::string> &keys) {
    std::vector<std::string> prefixedKeys;
    prefixedKeys.reserve(keys.size());
    for (const std::string &key : keys) {
        prefixedKeys.emplace_back(keyPrefix_ + key);
    }
    const bool hasWaitDeadline = timeout_ != kNoTimeout && timeout_.count() > 0;
    const auto waitBudget
        = hasWaitDeadline ? timeout_ : std::chrono::milliseconds(0);
    const auto waitDeadline = Clock::now() + waitBudget;
    auto lock = lockBefore(waitDeadline, hasWaitDeadline);
    if (!lock.owns_lock()) {
        throw std::runtime_error(waitTimeoutMessage(prefixedKeys, waitBudget));
    }
    doWait(prefixedKeys,
           waitDeadline,
           hasWaitDeadline,
           waitBudget,
           true,
           "wait",
           lock);

    const auto recvBudget = defaultReceiveTimeout();
    const auto recvDeadline = Clock::now() + recvBudget;
    return runBoundedRpc("MULTI_GET", recvDeadline, true, recvBudget, [&]() {
        detail::TCPClient &client = requireClient();
        detail::SendBuffer buffer(
            client, detail::QueryType::MULTI_GET, recvDeadline, true);
        buffer.appendValue(keys.size());
        for (auto &key : prefixedKeys) {
            buffer.appendString(key);
        }
        buffer.flush();

        std::vector<std::vector<uint8_t>> result;
        result.reserve(keys.size());
        for (size_t i = 0; i < keys.size(); ++i) {
            std::vector<std::uint8_t> item;
            if (!client.receiveBitsUntil(item, recvDeadline, true)) {
                throw detail::DeadlineExceeded();
            }
            result.emplace_back(std::move(item));
        }
        return result;
    });
}

void TCPStore::multiSet(const std::vector<std::string> &keys,
                        const std::vector<std::vector<uint8_t>> &values) {
    assert(keys.size() == values.size());
    const std::lock_guard<std::timed_mutex> lock(activeOpLock_);

    detail::TCPClient &client = requireClient();
    detail::SendBuffer buffer(client, detail::QueryType::MULTI_SET);
    buffer.appendValue<std::int64_t>(keys.size());
    for (int i = 0; i < keys.size(); i++) {
        buffer.appendString(keyPrefix_ + keys[i]);
        buffer.appendBytes(values[i]);
    }
    buffer.flush();
}

bool TCPStore::hasExtendedApi() const { return true; }

void TCPStore::set(const std::string &key, const std::vector<char> &data) {
    set(key, data, defaultReceiveTimeout());
}

void TCPStore::set(const std::string &key,
                   const std::vector<char> &data,
                   const std::chrono::milliseconds &timeout) {
    std::vector<uint8_t> dataSet(data.begin(), data.end());
    setTCP(key, dataSet, timeout);
}

std::vector<char> TCPStore::get(const std::string &key) {
    std::vector<uint8_t> data = getTCP(key);
    return std::vector<char>(data.begin(), data.end());
}

std::vector<char> TCPStore::get(const std::string &key,
                                const std::chrono::milliseconds &timeout) {
    std::vector<uint8_t> data = getTCP(key, timeout);
    return std::vector<char>(data.begin(), data.end());
}

}  // namespace xoscar
