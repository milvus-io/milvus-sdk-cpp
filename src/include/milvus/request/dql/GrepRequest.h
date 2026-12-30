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

#include <milvus/thirdparty/nlohmann/json.hpp>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "./QueryRequest.h"
#include "milvus/Export.h"
#include "milvus/Status.h"

namespace milvus {

/**
 * @brief Used by MilvusClientV2::Grep()
 *
 * Matches a VarChar/Text field against an rg-style pattern by running a
 * QUERY_SCAN-stage grep function chain through ordinary query semantics. Each
 * returned row carries a column named by MatchField() with the matching-line
 * details (content, line_number, line_start_offset, starts, ends). Requires a
 * server supporting QueryScan; older servers may ignore the chain.
 */
class MILVUS_SDK_API GrepRequest {
 public:
    /**
     * @brief Constructor
     */
    GrepRequest() = default;

    /**
     * @brief Get the target db name.
     * @return the database name.
     */
    const std::string&
    DatabaseName() const;

    /**
     * @brief Set the target db name, use default database if it is empty.
     * @param [in] db_name the DB name.
     */
    void
    SetDatabaseName(const std::string& db_name);

    /**
     * @brief Set the target db name.
     * @param [in] db_name the DB name.
     */
    GrepRequest&
    WithDatabaseName(const std::string& db_name);

    /**
     * @brief Get the collection name.
     * @return the collection name.
     */
    const std::string&
    CollectionName() const;

    /**
     * @brief Set the collection name.
     * @param [in] collection_name the collection name.
     */
    void
    SetCollectionName(const std::string& collection_name);

    /**
     * @brief Set the collection name.
     * @param [in] collection_name the collection name.
     */
    GrepRequest&
    WithCollectionName(const std::string& collection_name);

    /**
     * @brief Get the partition names.
     * @return the partition names.
     */
    const std::set<std::string>&
    PartitionNames() const;

    /**
     * @brief Set the partition names.
     * @param [in] partition_names the partition names.
     */
    void
    SetPartitionNames(std::set<std::string>&& partition_names);

    /**
     * @brief Set the partition names.
     * @param [in] partition_names the partition names.
     */
    GrepRequest&
    WithPartitionNames(std::set<std::string>&& partition_names);

    /**
     * @brief Add a partition name.
     * @param [in] partition_name the partition name.
     */
    GrepRequest&
    AddPartitionName(const std::string& partition_name);

    /**
     * @brief Get the VarChar/Text field to match.
     * @return the text field.
     */
    const std::string&
    TextField() const;

    /**
     * @brief Set the VarChar/Text field to match.
     * @param [in] text_field the text field.
     */
    void
    SetTextField(const std::string& text_field);

    /**
     * @brief Set the VarChar/Text field to match.
     * @param [in] text_field the text field.
     */
    GrepRequest&
    WithTextField(const std::string& text_field);

    /**
     * @brief Get the raw rg-style arguments, e.g. "-i -e 'milvus'".
     * @return the args.
     */
    const std::string&
    Args() const;

    /**
     * @brief Set the raw rg-style arguments, e.g. "-i -e 'milvus'".
     * Forwarded unchanged; the server validates supported flags and patterns.
     * @param [in] args the args.
     */
    void
    SetArgs(const std::string& args);

    /**
     * @brief Set the raw rg-style arguments.
     * @param [in] args the args.
     */
    GrepRequest&
    WithArgs(const std::string& args);

    /**
     * @brief Get the query expression selecting candidate documents.
     * @return the filter.
     */
    const std::string&
    Filter() const;

    /**
     * @brief Set the query expression selecting candidate documents.
     * @param [in] filter the filter.
     */
    void
    SetFilter(const std::string& filter);

    /**
     * @brief Set the query expression selecting candidate documents.
     * @param [in] filter the filter.
     */
    GrepRequest&
    WithFilter(const std::string& filter);

    /**
     * @brief Get the filter templates.
     * @return the filter templates.
     */
    const std::unordered_map<std::string, nlohmann::json>&
    FilterTemplates() const;

    /**
     * @brief Set the filter templates.
     * @param [in] filter_templates the filter templates.
     */
    void
    SetFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates);

    /**
     * @brief Set the filter templates.
     * @param [in] filter_templates the filter templates.
     */
    GrepRequest&
    WithFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates);

    /**
     * @brief Add a filter template.
     * @param [in] key the key.
     * @param [in] filter_template the filter template.
     */
    GrepRequest&
    AddFilterTemplate(const std::string& key, const nlohmann::json& filter_template);

    /**
     * @brief Get the output fields to return.
     * @return the output fields.
     */
    const std::set<std::string>&
    OutputFields() const;

    /**
     * @brief Set the output fields to return.
     * @param [in] output_fields the output fields.
     */
    void
    SetOutputFields(std::set<std::string>&& output_fields);

    /**
     * @brief Set the output fields to return.
     * @param [in] output_fields the output fields.
     */
    GrepRequest&
    WithOutputFields(std::set<std::string>&& output_fields);

    /**
     * @brief Add an output field.
     * @param [in] output_field the output field.
     */
    GrepRequest&
    AddOutputField(const std::string& output_field);

    /**
     * @brief Get the maximum number of matching documents to return.
     * @return the limit.
     */
    int64_t
    Limit() const;

    /**
     * @brief Set the maximum number of matching documents to return, not matching lines.
     * @param [in] limit the limit.
     */
    void
    SetLimit(int64_t limit);

    /**
     * @brief Set the maximum number of matching documents to return.
     * @param [in] limit the limit.
     */
    GrepRequest&
    WithLimit(int64_t limit);

    /**
     * @brief Get the number of matching documents to skip.
     * @return the offset.
     */
    int64_t
    Offset() const;

    /**
     * @brief Set the number of matching documents to skip.
     * @param [in] offset the offset.
     */
    void
    SetOffset(int64_t offset);

    /**
     * @brief Set the number of matching documents to skip.
     * @param [in] offset the offset.
     */
    GrepRequest&
    WithOffset(int64_t offset);

    /**
     * @brief Get whether growing segments are ignored.
     * @return the ignore growing.
     */
    bool
    IgnoreGrowing() const;

    /**
     * @brief Set whether growing segments are ignored.
     * @param [in] ignore_growing the ignore growing.
     */
    void
    SetIgnoreGrowing(bool ignore_growing);

    /**
     * @brief Set whether growing segments are ignored.
     * @param [in] ignore_growing the ignore growing.
     */
    GrepRequest&
    WithIgnoreGrowing(bool ignore_growing);

    /**
     * @brief Get the timezone, takes effect for Timestamptz field.
     * @return the timezone.
     */
    const std::string&
    Timezone() const;

    /**
     * @brief Set the timezone, takes effect for Timestamptz field.
     * @param [in] timezone the timezone.
     */
    void
    SetTimezone(const std::string& timezone);

    /**
     * @brief Set the timezone.
     * @param [in] timezone the timezone.
     */
    GrepRequest&
    WithTimezone(const std::string& timezone);

    /**
     * @brief Get the consistency level.
     * @return the consistency level.
     */
    ConsistencyLevel
    GetConsistencyLevel() const;

    /**
     * @brief Set the consistency level.
     * @param [in] consistency_level the consistency level.
     */
    void
    SetConsistencyLevel(ConsistencyLevel consistency_level);

    /**
     * @brief Set the consistency level.
     * @param [in] consistency_level the consistency level.
     */
    GrepRequest&
    WithConsistencyLevel(ConsistencyLevel consistency_level);

    /**
     * @brief Get the result column carrying matching-line details.
     * @return the match field.
     */
    const std::string&
    MatchField() const;

    /**
     * @brief Set the result column carrying matching-line details.
     * Must not collide with a collection or system field.
     * @param [in] match_field the match field.
     */
    void
    SetMatchField(const std::string& match_field);

    /**
     * @brief Set the result column carrying matching-line details.
     * @param [in] match_field the match field.
     */
    GrepRequest&
    WithMatchField(const std::string& match_field);

    /**
     * @brief Get the application-level RLS principal name.
     * @return the principal name.
     */
    const std::string&
    RLSPrincipal() const;

    /**
     * @brief Set the application-level RLS principal name.
     * @param [in] principal the principal name.
     */
    void
    SetRLSPrincipal(const std::string& principal);

    /**
     * @brief Set the application-level RLS principal name.
     * @param [in] principal the principal name.
     */
    GrepRequest&
    WithRLSPrincipal(const std::string& principal);

    /**
     * @brief Get the flag to bypass RLS enforcement for this request.
     * @return the skip flag.
     */
    bool
    SkipRLS() const;

    /**
     * @brief Set the flag to bypass RLS enforcement for this request.
     * @param [in] skip_rls the skip flag.
     */
    void
    SetSkipRLS(bool skip_rls);

    /**
     * @brief Set the flag to bypass RLS enforcement for this request.
     * @param [in] skip_rls the skip flag.
     */
    GrepRequest&
    WithSkipRLS(bool skip_rls);

    /**
     * @brief Validate the request.
     * @return Status the validation result.
     */
    Status
    Validate() const;

    /**
     * @brief Build the equivalent QueryRequest carrying a QUERY_SCAN grep function chain.
     * @return the query request.
     */
    QueryRequest
    ToQueryRequest() const;

 private:
    std::string database_name_;
    std::string collection_name_;
    std::set<std::string> partition_names_;
    std::string text_field_;
    std::string args_;
    std::string filter_;
    std::unordered_map<std::string, nlohmann::json> filter_templates_;
    std::set<std::string> output_fields_;
    int64_t limit_{100};
    int64_t offset_{0};
    bool ignore_growing_{false};
    std::string timezone_;
    ConsistencyLevel consistency_level_{ConsistencyLevel::NONE};
    std::string match_field_{"matches"};
    std::string rls_principal_;
    bool skip_rls_{false};
};

}  // namespace milvus
