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

#include "milvus/request/dql/ExecuteDqlRequest.h"

#include <utility>

namespace milvus {

const std::vector<SearchRequest>&
ExecuteDqlRequest::Requests() const {
    return requests_;
}

void
ExecuteDqlRequest::SetRequests(std::vector<SearchRequest>&& requests) {
    requests_ = std::move(requests);
}

ExecuteDqlRequest&
ExecuteDqlRequest::WithRequests(std::vector<SearchRequest>&& requests) {
    SetRequests(std::move(requests));
    return *this;
}

ExecuteDqlRequest&
ExecuteDqlRequest::AddRequest(SearchRequest request) {
    requests_.emplace_back(std::move(request));
    return *this;
}

uint32_t
ExecuteDqlRequest::MaxConcurrency() const {
    return max_concurrency_;
}

void
ExecuteDqlRequest::SetMaxConcurrency(uint32_t max_concurrency) {
    max_concurrency_ = max_concurrency;
}

ExecuteDqlRequest&
ExecuteDqlRequest::WithMaxConcurrency(uint32_t max_concurrency) {
    SetMaxConcurrency(max_concurrency);
    return *this;
}

bool
ExecuteDqlRequest::HasTimeoutMs() const {
    return has_timeout_ms_;
}

int64_t
ExecuteDqlRequest::TimeoutMs() const {
    return timeout_ms_;
}

void
ExecuteDqlRequest::SetTimeoutMs(int64_t timeout_ms) {
    timeout_ms_ = timeout_ms;
    has_timeout_ms_ = true;
}

ExecuteDqlRequest&
ExecuteDqlRequest::WithTimeoutMs(int64_t timeout_ms) {
    SetTimeoutMs(timeout_ms);
    return *this;
}

Status
ExecuteDqlRequest::Validate() const {
    if (requests_.empty()) {
        return {StatusCode::INVALID_ARGUMENT, "ExecuteDql request list cannot be empty"};
    }
    if (has_timeout_ms_ && timeout_ms_ < 0) {
        return {StatusCode::INVALID_ARGUMENT, "ExecuteDql timeout_ms must be non-negative"};
    }
    for (auto i = 0; i < requests_.size(); ++i) {
        auto status = requests_[i].Validate();
        if (!status.IsOk()) {
            return {status.Code(), "item " + std::to_string(i) + ": " + status.Message()};
        }
    }
    return Status::OK();
}

}  // namespace milvus
