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

#include "common.pb.h"
#include "milvus.pb.h"
#include "milvus/request/dql/HybridSearchRequest.h"
#include "milvus/request/dql/QueryIteratorRequest.h"
#include "milvus/request/dql/QueryRequest.h"
#include "milvus/request/dql/SearchIteratorRequest.h"
#include "milvus/request/dql/SearchRequest.h"
#include "milvus/types/AggregationBucket.h"
#include "milvus/types/FieldData.h"
#include "milvus/types/HybridSearchArguments.h"
#include "milvus/types/IteratorArguments.h"
#include "milvus/types/QueryArguments.h"
#include "milvus/types/QueryResults.h"
#include "milvus/types/SearchArguments.h"
#include "milvus/types/SearchResults.h"
#include "schema.pb.h"

namespace milvus {
class SearchResponse;
class QueryResponse;
class DqlResult;

/**
 * @brief Escape a server-returned value for safe interpolation into a Milvus filter-expression
 * string literal (single- or double-quoted). Milvus expression literals terminate on an unescaped
 * quote/backslash and cannot contain raw line breaks, so values such as VARCHAR primary keys must
 * be escaped before being embedded, otherwise a crafted value could inject expression clauses.
 */
inline std::string
EscapeExprStringValue(const std::string& value) {
    std::string escaped;
    escaped.reserve(value.size());
    for (const char c : value) {
        switch (c) {
            case '\\':
                escaped += "\\\\";
                break;
            case '"':
                escaped += "\\\"";
                break;
            case '\'':
                escaped += "\\'";
                break;
            case '\r':
                escaped += "\\r";
                break;
            case '\n':
                escaped += "\\n";
                break;
            case '\t':
                escaped += "\\t";
                break;
            default:
                escaped += c;
                break;
        }
    }
    return escaped;
}

Status
CreateMilvusFieldData(const proto::schema::FieldData& proto_data, size_t offset, size_t count,
                      FieldDataPtr& field_data);

Status
CreateMilvusFieldData(const proto::schema::FieldData& proto_data, FieldDataPtr& field_data);

/**
 * @brief Detect whether a query expression invokes the Milvus `element_filter()` function.
 *
 * Element-filter queries are served with pages capped by element count and resume via the
 * `query_iter_last_pk` / `query_iter_last_element_offset` params, so the query iterator must
 * know in advance whether an expression is element-level. The detector matches the
 * `element_filter` identifier (case-insensitive, optional whitespace before `(`) while rejecting
 * longer identifiers such as `element_filtered_value` or `myelement_filter(`. String-literal
 * contents are not parsed, so `field == "element_filter(x)"` is conservatively reported as
 * element-level; this is harmless because non-element queries return no element_indices.
 */
bool
IsElementFilterExpr(const std::string& expr);

/**
 * @brief Expand an element-filter result into one row per matched element with an offset column.
 *
 * The server returns element-filter pages as entity rows plus one `element_indices` list per
 * entity (the positions of the matched elements inside the entity's array field). This expands
 * each entity row into `len(element_indices[i])` rows -- one per matched element -- by gathering
 * every column through the entity index repeated per element, then appends an Int64 `offset`
 * column holding the matched element positions. Ordinary results without element_indices pass
 * through unchanged.
 * @param [in] src the element-filter query result (entity rows + element_indices).
 * @param [in] offset_name the preferred name of the appended element-offset column.
 * @param [out] target the expanded result, one row per matched element.
 * @param [out] effective_offset_name the column name actually used for the element offset
 * ("_offset" instead of offset_name when the server also returned a real field of that name).
 */
Status
ExpandElementRows(const QueryResults& src, const std::string& offset_name, QueryResults& target,
                  std::string* effective_offset_name = nullptr);

Status
ConvertStructFieldData(const proto::schema::FieldData& proto_data, size_t offset, size_t count,
                       FieldDataPtr& field_data);

FieldDataPtr
CreateIDField(const std::string& name, const proto::schema::IDs& ids, size_t offset, size_t size);

FieldDataPtr
CreateScoreField(const std::string& name, const proto::schema::SearchResultData& data, size_t offset, size_t size);

Status
SetTargetVectors(const FieldDataPtr& vectors, proto::milvus::SearchRequest* rpc_request);

void
SetExtraParams(const std::unordered_map<std::string, std::string>& params,
               ::google::protobuf::RepeatedPtrField<proto::common::KeyValuePair>* kv_pairs);

Status
GetRowsFromFieldsData(const std::vector<FieldDataPtr>& fields, const std::set<std::string>& output_names,
                      EntityRows& rows);

Status
GetRowFromFieldsData(const std::vector<FieldDataPtr>& fields, size_t i, const std::set<std::string>& output_names,
                     EntityRow& row);

uint64_t
DeduceGuaranteeTimestamp(const ConsistencyLevel& level, const std::string& endpoint, const std::string& db_name,
                         const std::string& collection_name);

Status
ConvertFilterTemplates(const std::unordered_map<std::string, nlohmann::json>& templates,
                       ::google::protobuf::Map<std::string, proto::schema::TemplateValue>* rpc_templates);

template <typename T>
Status
ConvertQueryRequest(const T& request, const std::string& current_db, proto::milvus::QueryRequest& rpc_request,
                    const std::string& cluster_id = "", const std::string& endpoint = "");

Status
ConvertQueryResults(const proto::milvus::QueryResults& rpc_results, QueryResults& results);

template <typename T>
Status
ConvertSearchRequest(const T& request, const std::string& current_db, proto::milvus::SearchRequest& rpc_request,
                     const std::string& cluster_id = "", const std::string& endpoint = "");

/**
 * @brief Convert a SearchRequest into a proto SearchRequest including the rerank,
 * function-chain and search-aggregation extras. Shared by the single Search() and
 * the ExecuteDql() batch paths so both stay synchronized.
 * @param [in] request the search request.
 * @param [in] current_db the current database.
 * @param [out] rpc_request the proto search request.
 * @param [in] cluster_id the cluster id.
 * @param [in] endpoint the server endpoint.
 * @return Status the conversion result.
 */
Status
ConvertSearchRequestWithExtras(const SearchRequest& request, const std::string& current_db,
                               proto::milvus::SearchRequest& rpc_request, const std::string& cluster_id = "",
                               const std::string& endpoint = "");

Status
ConvertSearchResults(const proto::milvus::SearchResults& rpc_results, const std::string& pk_name,
                     SearchResults& results);

void
ConvertSearchAggregation(const SearchAggregation& aggregation, proto::common::SearchAggregationSpec& rpc_aggregation);

Status
ConvertAggregationBuckets(const proto::milvus::SearchResults& rpc_results, AggregationBuckets& buckets);

template <typename T>
void
FillResponseExtraInfo(const proto::common::Status& status, T& response);

template <typename T>
Status
ConvertHybridSearchRequest(const T& request, const std::string& current_db,
                           proto::milvus::HybridSearchRequest& rpc_request, const std::string& cluster_id = "",
                           const std::string& endpoint = "");

Status
CopyFieldData(const FieldDataPtr& src, uint64_t from, uint64_t to, FieldDataPtr& target);

/**
 * @brief Copy the rows at the given indices into a new FieldData in one pass.
 * The kept rows keep the order they appear in `indices`. Reserved ahead of time,
 * so it avoids the per-row allocation of CopyFieldData + AppendFieldData loops.
 */
Status
CopyFieldDataByIndices(const FieldDataPtr& src, const std::vector<uint64_t>& indices, FieldDataPtr& target);

Status
CopyFieldsData(const std::vector<FieldDataPtr>& src, uint64_t from, uint64_t to, std::vector<FieldDataPtr>& target);

Status
AppendFieldData(const FieldDataPtr& from, FieldDataPtr& to);

Status
AppendSearchResult(const SingleResult& from, SingleResult& to);

Status
IsAmbiguousParam(const std::string& key);

/**
 * @brief Validate the stage, operations, and expressions of the given function chains.
 * @param [in] function_chains the function chains.
 * @return Status::OK when valid, otherwise an INVALID_ARGUMENT error.
 */
Status
ValidateFunctionChains(const std::vector<FunctionChain>& function_chains);

//////////////////////////////////////////////////////////////////////////////////////////////////////////////
// explicitly instantiation of template methods to avoid link error
// query
extern template Status
ConvertQueryRequest<QueryIteratorArguments>(const QueryIteratorArguments&, const std::string&,
                                            proto::milvus::QueryRequest&, const std::string&, const std::string&);

extern template Status
ConvertQueryRequest<QueryArguments>(const QueryArguments&, const std::string&, proto::milvus::QueryRequest&,
                                    const std::string&, const std::string&);

extern template Status
ConvertQueryRequest<QueryIteratorRequest>(const QueryIteratorRequest&, const std::string&, proto::milvus::QueryRequest&,
                                          const std::string&, const std::string&);

extern template Status
ConvertQueryRequest<QueryRequest>(const QueryRequest&, const std::string&, proto::milvus::QueryRequest&,
                                  const std::string&, const std::string&);

// search
extern template Status
ConvertSearchRequest<SearchIteratorArguments>(const SearchIteratorArguments&, const std::string&,
                                              proto::milvus::SearchRequest&, const std::string&, const std::string&);

extern template Status
ConvertSearchRequest<SearchArguments>(const SearchArguments&, const std::string&, proto::milvus::SearchRequest&,
                                      const std::string&, const std::string&);

extern template Status
ConvertSearchRequest<SearchIteratorRequest>(const SearchIteratorRequest&, const std::string&,
                                            proto::milvus::SearchRequest&, const std::string&, const std::string&);

extern template Status
ConvertSearchRequest<SearchRequest>(const SearchRequest&, const std::string&, proto::milvus::SearchRequest&,
                                    const std::string&, const std::string&);

// hybrid search
extern template Status
ConvertHybridSearchRequest<HybridSearchArguments>(const HybridSearchArguments&, const std::string&,
                                                  proto::milvus::HybridSearchRequest&, const std::string&,
                                                  const std::string&);

extern template Status
ConvertHybridSearchRequest<HybridSearchRequest>(const HybridSearchRequest&, const std::string&,
                                                proto::milvus::HybridSearchRequest&, const std::string&,
                                                const std::string&);

// response extra info
extern template void
FillResponseExtraInfo<SearchResponse>(const proto::common::Status&, SearchResponse&);

extern template void
FillResponseExtraInfo<QueryResponse>(const proto::common::Status&, QueryResponse&);

extern template void
FillResponseExtraInfo<DqlResult>(const proto::common::Status&, DqlResult&);

}  // namespace milvus
