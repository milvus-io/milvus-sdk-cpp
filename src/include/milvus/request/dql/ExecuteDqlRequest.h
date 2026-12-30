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
// See the License for the specific language governing permissions
// and limitations under the License.

#pragma once

#include <cstdint>
#include <vector>

#include "./SearchRequest.h"
#include "milvus/Export.h"
#include "milvus/Status.h"

namespace milvus {

/**
 * @brief Used by MilvusClientV2::ExecuteDql()
 *
 * Executes an ordered batch of independent read-only search requests in a single
 * RPC. Each item may target a different database and collection.
 */
class MILVUS_SDK_API ExecuteDqlRequest {
 public:
    /**
     * @brief Constructor
     */
    ExecuteDqlRequest() = default;

    /**
     * @brief Get the ordered list of search requests.
     * @return the requests.
     */
    const std::vector<SearchRequest>&
    Requests() const;

    /**
     * @brief Set the ordered list of search requests.
     * @param [in] requests the requests.
     */
    void
    SetRequests(std::vector<SearchRequest>&& requests);

    /**
     * @brief Set the ordered list of search requests.
     * @param [in] requests the requests.
     */
    ExecuteDqlRequest&
    WithRequests(std::vector<SearchRequest>&& requests);

    /**
     * @brief Add a search request to the batch.
     * @param [in] request the request.
     */
    ExecuteDqlRequest&
    AddRequest(SearchRequest request);

    /**
     * @brief Get the maximum number of concurrent sub-requests on the server.
     * @return the max concurrency, 0 means the server default.
     */
    uint32_t
    MaxConcurrency() const;

    /**
     * @brief Set the maximum number of concurrent sub-requests on the server.
     * 0 uses the server default.
     * @param [in] max_concurrency the max concurrency.
     */
    void
    SetMaxConcurrency(uint32_t max_concurrency);

    /**
     * @brief Set the maximum number of concurrent sub-requests on the server.
     * @param [in] max_concurrency the max concurrency.
     */
    ExecuteDqlRequest&
    WithMaxConcurrency(uint32_t max_concurrency);

    /**
     * @brief Whether a shared execution budget is set.
     * @return true when a timeout budget is set.
     */
    bool
    HasTimeoutMs() const;

    /**
     * @brief Get the shared execution budget in milliseconds.
     * @return the timeout ms.
     */
    int64_t
    TimeoutMs() const;

    /**
     * @brief Set the shared execution budget in milliseconds.
     * Zero exhausts the budget immediately; unset omits the budget.
     * @param [in] timeout_ms the timeout ms.
     */
    void
    SetTimeoutMs(int64_t timeout_ms);

    /**
     * @brief Set the shared execution budget in milliseconds.
     * @param [in] timeout_ms the timeout ms.
     */
    ExecuteDqlRequest&
    WithTimeoutMs(int64_t timeout_ms);

    /**
     * @brief Validate the request.
     * @return Status the validation result.
     */
    Status
    Validate() const;

 private:
    std::vector<SearchRequest> requests_;
    uint32_t max_concurrency_{0};
    int64_t timeout_ms_{0};
    bool has_timeout_ms_{false};
};

}  // namespace milvus
