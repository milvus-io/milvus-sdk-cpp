// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <string>

#include "milvus/Export.h"

/**
 * @brief Milvus SDK namespace
 */
namespace milvus {

/**
 * @brief Status code for SDK interface return
 */
enum class StatusCode {
    OK = 0,

    // system error section
    UNKNOWN_ERROR = 1,
    NOT_SUPPORTED,
    NOT_CONNECTED,
    CLIENT_BUSY,

    // function error section
    INVALID_ARGUMENT = 1000,
    INVALID_AGUMENT = 1000,  // deprecated: spelling mistake, use INVALID_ARGUMENT instead
    RPC_FAILED,
    SERVER_FAILED,
    TIMEOUT,

    // validation error
    DIMENSION_NOT_EQUAL = 2000,
    VECTOR_IS_EMPTY,
    JSON_PARSE_ERROR,
    DATA_UNMATCH_SCHEMA,  // this error code is to determine whether to update collection schema cache
};

/**
 * @brief Status code and message returned by SDK interface.
 */
class MILVUS_SDK_API Status {
 public:
    /**
     * @brief Constructor of Status
     * @param [in] code the code.
     * @param [in] msg the msg.
     */
    Status(StatusCode code, std::string msg);

    /**
     * @brief Construct a Status carrying both client-side and server-side error details.
     *
     * @param [in] code client-side status code.
     * @param [in] msg error message.
     * @param [in] rpc_err_code error code from the gRPC library.
     * @param [in] server_err_code server-side error code (Milvus v2.4+).
     * @param [in] legacy_server_code legacy server-side error code (Milvus v2.2/v2.3).
     */
    Status(StatusCode code, std::string msg, int32_t rpc_err_code, int32_t server_err_code, int32_t legacy_server_code);

    /**
     * @brief Construct a success Status (equivalent to Status::OK()).
     */
    Status();

    /**
     * @brief A success status.
     * @return a success status.
     */
    static Status
    OK();

    /**
     * @brief Wrap a Status with extra context while preserving all error details.
     *
     * The message becomes "prefix + original message"; the code and the rpc/server/legacy
     * server error codes are copied unchanged. A non-OK Status therefore keeps its
     * actionable server-side error code after being wrapped.
     *
     * @param [in] status the original status.
     * @param [in] prefix context text prepended to the original message.
     * @return an OK status unchanged, or a wrapped non-OK status carrying the original
     *         code, error codes, and a prefixed message.
     */
    static Status
    Wrap(const Status& status, const std::string& prefix);

    /**
     * @brief Indicate the status is ok.
     * @return true if the status is ok.
     */
    bool
    IsOk() const;

    /**
     * @brief Return the status code(general client-side error code).
     * @return the code.
     */
    StatusCode
    Code() const;

    /**
     * @brief Return the error message.
     * @return the message.
     */
    const std::string&
    Message() const;

    /**
     * @brief The error code from gRPC lib, which are listed here:
     *      https://grpc.github.io/grpc/cpp/md_doc_statuscodes.html
     * @return the RPC err code.
     */
    int32_t
    RpcErrCode() const;

    /**
     * @brief The server-side error code of milvus v2.4 and later versions.
     * @return the server code.
     */
    int32_t
    ServerCode() const;

    /**
     * @brief The legacy server-side error code of milvus v2.2/v2.3.
     * @return the legacy server code.
     */
    int32_t
    LegacyServerCode() const;

 private:
    StatusCode code_{StatusCode::OK};
    std::string msg_{"OK"};

    int32_t rpc_err_code_{0};        // rpc error code
    int32_t server_err_code_{0};     // v2.3+ server returns this code
    int32_t legacy_server_code_{0};  // to compatible with v2.2.x server
};

}  // namespace milvus
