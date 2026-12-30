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

#include <vector>

#include "../../types/AggregationBucket.h"
#include "../../types/SearchResults.h"
#include "milvus/Export.h"
#include "milvus/Status.h"

namespace milvus {

/**
 * @brief A single result of an ExecuteDql() batch item.
 *
 * Mirrors pymilvus DQLResult: Ok() tells whether this item succeeded, while the
 * error details are available from Status() when it failed.
 */
class MILVUS_SDK_API DqlResult {
 public:
    /**
     * @brief Constructor
     */
    DqlResult() = default;

    /**
     * @brief Whether this item succeeded.
     * @return true when the item execution status is OK and a search payload is present.
     */
    bool
    Ok() const;

    /**
     * @brief Get the execution status of this item.
     * @return the status.
     */
    const Status&
    GetStatus() const;

    /**
     * @brief Set the execution status of this item.
     * @param [in] status the status.
     */
    void
    SetStatus(Status status);

    /**
     * @brief Whether this item carries a search result payload.
     * @return true when the search results are available.
     */
    bool
    HasSearch() const;

    /**
     * @brief Get the search results of this item.
     * @return the search results.
     */
    const SearchResults&
    Search() const;

    /**
     * @brief Set the search results of this item.
     * @param [in] search the search.
     */
    void
    SetSearch(SearchResults&& search);

    /**
     * @brief Whether this item carries aggregation buckets.
     * @return true when aggregation buckets are available.
     */
    bool
    HasAggregationBuckets() const;

    /**
     * @brief Get the aggregation buckets of this item.
     * @return the aggregation buckets.
     */
    const milvus::AggregationBuckets&
    AggregationBuckets() const;

    /**
     * @brief Set the aggregation buckets of this item.
     * @param [in] aggregation_buckets the aggregation buckets.
     */
    void
    SetAggregationBuckets(milvus::AggregationBuckets&& aggregation_buckets);

    /**
     * @brief Get the session timestamp of this item's search, used to guarantee
     * consistency in a session.
     * @return the session ts.
     */
    uint64_t
    SessionTs() const;

    /**
     * @brief Set the session timestamp of this item's search.
     * @param [in] session_ts the session ts.
     */
    void
    SetSessionTs(uint64_t session_ts);

    /**
     * @brief Get the execution cost of this item's search in cost units, -1 when not reported.
     * @return the cost.
     */
    int64_t
    Cost() const;

    /**
     * @brief Set the execution cost of this item's search in cost units.
     * @param [in] cost the cost.
     */
    void
    SetCost(int64_t cost);

    /**
     * @brief Get the number of bytes read from remote storage during this item's search,
     * -1 when not reported.
     * @return the scanned remote bytes.
     */
    int64_t
    ScannedRemoteBytes() const;

    /**
     * @brief Set the number of bytes read from remote storage during this item's search.
     * @param [in] scanned_remote_bytes the scanned remote bytes.
     */
    void
    SetScannedRemoteBytes(int64_t scanned_remote_bytes);

    /**
     * @brief Get the total number of bytes scanned by this item's search, -1 when not reported.
     * @return the scanned total bytes.
     */
    int64_t
    ScannedTotalBytes() const;

    /**
     * @brief Set the total number of bytes scanned by this item's search.
     * @param [in] scanned_total_bytes the scanned total bytes.
     */
    void
    SetScannedTotalBytes(int64_t scanned_total_bytes);

    /**
     * @brief Get the cache hit ratio of this item's search (0.0 to 1.0), -1.0 when not reported.
     * @return the cache hit ratio.
     */
    float
    CacheHitRatio() const;

    /**
     * @brief Set the cache hit ratio of this item's search.
     * @param [in] cache_hit_ratio the cache hit ratio.
     */
    void
    SetCacheHitRatio(float cache_hit_ratio);

 private:
    Status status_;
    SearchResults search_;
    bool has_search_{false};
    milvus::AggregationBuckets aggregation_buckets_;
    uint64_t session_ts_{0};
    int64_t cost_{-1};
    int64_t scanned_remote_bytes_{-1};
    int64_t scanned_total_bytes_{-1};
    float cache_hit_ratio_{-1.0f};
};

/**
 * @brief Used by MilvusClientV2::ExecuteDql()
 */
class MILVUS_SDK_API ExecuteDqlResponse {
 public:
    /**
     * @brief Constructor
     */
    ExecuteDqlResponse() = default;

    /**
     * @brief Get the per-item results in input order.
     * @return the results.
     */
    const std::vector<DqlResult>&
    Results() const;

    /**
     * @brief Set the per-item results in input order.
     * @param [in] results the results.
     */
    void
    SetResults(std::vector<DqlResult>&& results);

 private:
    std::vector<DqlResult> results_;
};

}  // namespace milvus
