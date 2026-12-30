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

#include <cstdint>
#include <vector>

#include "IDArray.h"
#include "milvus/Export.h"

namespace milvus {

/**
 * @brief Result returned by MilvusClient::Insert(), MilvusClient::Upsert() and MilvusClient::Delete().
 */
class MILVUS_SDK_API DmlResults {
 public:
    /**
     * @brief The id array for entities which are inserted or deleted.
     * @return the ID array.
     */
    const IDArray&
    IdArray() const;

    /**
     * @brief Set the id array.
     * @param [in] id_array the ID array.
     */
    void
    SetIdArray(const IDArray& id_array);

    /**
     * @brief Set the id array.
     * @param [in] id_array the ID array.
     */
    void
    SetIdArray(IDArray&& id_array);

    /**
     * @brief The operation timestamp marked by server side.
     * @return the timestamp.
     */
    uint64_t
    Timestamp() const;

    /**
     * @brief Set operation timestamp.
     * @param [in] timestamp the timestamp.
     */
    void
    SetTimestamp(uint64_t timestamp);

    /**
     * @brief The number of inserted rows.
     * @return the insert count.
     */
    uint64_t
    InsertCount() const;

    /**
     * @brief Set number of inserted rows.
     * @param [in] count the count.
     */
    void
    SetInsertCount(uint64_t count);

    /**
     * @brief The number of deleted rows.
     * @return the delete count.
     */
    uint64_t
    DeleteCount() const;

    /**
     * @brief Set number of deleted rows.
     * @param [in] count the count.
     */
    void
    SetDeleteCount(uint64_t count);

    /**
     * @brief The number of upserted rows.
     * @return the upsert count.
     */
    uint64_t
    UpsertCount() const;

    /**
     * @brief Set number of upserted rows.
     * @param [in] count the count.
     */
    void
    SetUpsertCount(uint64_t count);

    /**
     * @brief The indexes of the request rows that were committed, in request order.
     * @return the success indexes. Empty when the server does not report them.
     */
    const std::vector<uint32_t>&
    SuccIndex() const;

    /**
     * @brief Set the indexes of the request rows that were committed.
     * @param [in] succ_index the success indexes.
     */
    void
    SetSuccIndex(std::vector<uint32_t> succ_index);

    /**
     * @brief The operation cost in VCU reported by the server, -1 when unavailable.
     * @return the cost.
     */
    int64_t
    Cost() const;

    /**
     * @brief Set the operation cost reported by the server.
     * @param [in] cost the cost.
     */
    void
    SetCost(int64_t cost);

 private:
    IDArray id_array_{std::vector<int64_t>{}};
    uint64_t timestamp_{0};
    uint64_t insert_cnt_{0};
    uint64_t delete_cnt_{0};
    uint64_t upsert_cnt_{0};
    std::vector<uint32_t> succ_index_{};
    int64_t cost_{-1};
};

}  // namespace milvus
