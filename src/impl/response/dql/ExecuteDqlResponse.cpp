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

#include "milvus/response/dql/ExecuteDqlResponse.h"

#include <utility>

namespace milvus {

bool
DqlResult::Ok() const {
    return has_search_ && status_.IsOk();
}

const Status&
DqlResult::GetStatus() const {
    return status_;
}

void
DqlResult::SetStatus(Status status) {
    status_ = std::move(status);
}

bool
DqlResult::HasSearch() const {
    return has_search_;
}

const SearchResults&
DqlResult::Search() const {
    return search_;
}

void
DqlResult::SetSearch(SearchResults&& search) {
    search_ = std::move(search);
    has_search_ = true;
}

bool
DqlResult::HasAggregationBuckets() const {
    return !aggregation_buckets_.empty();
}

const milvus::AggregationBuckets&
DqlResult::AggregationBuckets() const {
    return aggregation_buckets_;
}

void
DqlResult::SetAggregationBuckets(milvus::AggregationBuckets&& aggregation_buckets) {
    aggregation_buckets_ = std::move(aggregation_buckets);
}

uint64_t
DqlResult::SessionTs() const {
    return session_ts_;
}

void
DqlResult::SetSessionTs(uint64_t session_ts) {
    session_ts_ = session_ts;
}

int64_t
DqlResult::Cost() const {
    return cost_;
}

void
DqlResult::SetCost(int64_t cost) {
    cost_ = cost;
}

int64_t
DqlResult::ScannedRemoteBytes() const {
    return scanned_remote_bytes_;
}

void
DqlResult::SetScannedRemoteBytes(int64_t scanned_remote_bytes) {
    scanned_remote_bytes_ = scanned_remote_bytes;
}

int64_t
DqlResult::ScannedTotalBytes() const {
    return scanned_total_bytes_;
}

void
DqlResult::SetScannedTotalBytes(int64_t scanned_total_bytes) {
    scanned_total_bytes_ = scanned_total_bytes;
}

float
DqlResult::CacheHitRatio() const {
    return cache_hit_ratio_;
}

void
DqlResult::SetCacheHitRatio(float cache_hit_ratio) {
    cache_hit_ratio_ = cache_hit_ratio;
}

const std::vector<DqlResult>&
ExecuteDqlResponse::Results() const {
    return results_;
}

void
ExecuteDqlResponse::SetResults(std::vector<DqlResult>&& results) {
    results_ = std::move(results);
}

}  // namespace milvus
