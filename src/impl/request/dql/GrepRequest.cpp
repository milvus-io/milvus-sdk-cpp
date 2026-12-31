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

#include "milvus/request/dql/GrepRequest.h"

#include <utility>

#include "milvus/types/FunctionChain.h"
#include "../../utils/MiscUtils.h"

namespace milvus {

const std::string&
GrepRequest::DatabaseName() const {
    return database_name_;
}

void
GrepRequest::SetDatabaseName(const std::string& db_name) {
    database_name_ = db_name;
}

GrepRequest&
GrepRequest::WithDatabaseName(const std::string& db_name) {
    SetDatabaseName(db_name);
    return *this;
}

const std::string&
GrepRequest::CollectionName() const {
    return collection_name_;
}

void
GrepRequest::SetCollectionName(const std::string& collection_name) {
    collection_name_ = collection_name;
}

GrepRequest&
GrepRequest::WithCollectionName(const std::string& collection_name) {
    SetCollectionName(collection_name);
    return *this;
}

const std::set<std::string>&
GrepRequest::PartitionNames() const {
    return partition_names_;
}

void
GrepRequest::SetPartitionNames(std::set<std::string>&& partition_names) {
    partition_names_ = std::move(partition_names);
}

GrepRequest&
GrepRequest::WithPartitionNames(std::set<std::string>&& partition_names) {
    SetPartitionNames(std::move(partition_names));
    return *this;
}

GrepRequest&
GrepRequest::AddPartitionName(const std::string& partition_name) {
    partition_names_.insert(partition_name);
    return *this;
}

const std::string&
GrepRequest::TextField() const {
    return text_field_;
}

void
GrepRequest::SetTextField(const std::string& text_field) {
    text_field_ = text_field;
}

GrepRequest&
GrepRequest::WithTextField(const std::string& text_field) {
    SetTextField(text_field);
    return *this;
}

const std::string&
GrepRequest::Args() const {
    return args_;
}

void
GrepRequest::SetArgs(const std::string& args) {
    args_ = args;
}

GrepRequest&
GrepRequest::WithArgs(const std::string& args) {
    SetArgs(args);
    return *this;
}

const std::string&
GrepRequest::Filter() const {
    return filter_;
}

void
GrepRequest::SetFilter(const std::string& filter) {
    filter_ = filter;
}

GrepRequest&
GrepRequest::WithFilter(const std::string& filter) {
    SetFilter(filter);
    return *this;
}

const std::unordered_map<std::string, nlohmann::json>&
GrepRequest::FilterTemplates() const {
    return filter_templates_;
}

void
GrepRequest::SetFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates) {
    filter_templates_ = std::move(filter_templates);
}

GrepRequest&
GrepRequest::WithFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates) {
    SetFilterTemplates(std::move(filter_templates));
    return *this;
}

GrepRequest&
GrepRequest::AddFilterTemplate(const std::string& key, const nlohmann::json& filter_template) {
    filter_templates_.emplace(key, filter_template);
    return *this;
}

const std::set<std::string>&
GrepRequest::OutputFields() const {
    return output_fields_;
}

void
GrepRequest::SetOutputFields(std::set<std::string>&& output_fields) {
    output_fields_ = std::move(output_fields);
}

GrepRequest&
GrepRequest::WithOutputFields(std::set<std::string>&& output_fields) {
    SetOutputFields(std::move(output_fields));
    return *this;
}

GrepRequest&
GrepRequest::AddOutputField(const std::string& output_field) {
    output_fields_.insert(output_field);
    return *this;
}

int64_t
GrepRequest::Limit() const {
    return limit_;
}

void
GrepRequest::SetLimit(int64_t limit) {
    limit_ = limit;
}

GrepRequest&
GrepRequest::WithLimit(int64_t limit) {
    SetLimit(limit);
    return *this;
}

int64_t
GrepRequest::Offset() const {
    return offset_;
}

void
GrepRequest::SetOffset(int64_t offset) {
    offset_ = offset;
}

GrepRequest&
GrepRequest::WithOffset(int64_t offset) {
    SetOffset(offset);
    return *this;
}

bool
GrepRequest::IgnoreGrowing() const {
    return ignore_growing_;
}

void
GrepRequest::SetIgnoreGrowing(bool ignore_growing) {
    ignore_growing_ = ignore_growing;
}

GrepRequest&
GrepRequest::WithIgnoreGrowing(bool ignore_growing) {
    SetIgnoreGrowing(ignore_growing);
    return *this;
}

const std::string&
GrepRequest::Timezone() const {
    return timezone_;
}

void
GrepRequest::SetTimezone(const std::string& timezone) {
    timezone_ = timezone;
}

GrepRequest&
GrepRequest::WithTimezone(const std::string& timezone) {
    SetTimezone(timezone);
    return *this;
}

ConsistencyLevel
GrepRequest::GetConsistencyLevel() const {
    return consistency_level_;
}

void
GrepRequest::SetConsistencyLevel(ConsistencyLevel consistency_level) {
    consistency_level_ = consistency_level;
}

GrepRequest&
GrepRequest::WithConsistencyLevel(ConsistencyLevel consistency_level) {
    SetConsistencyLevel(consistency_level);
    return *this;
}

const std::string&
GrepRequest::MatchField() const {
    return match_field_;
}

void
GrepRequest::SetMatchField(const std::string& match_field) {
    match_field_ = match_field;
}

GrepRequest&
GrepRequest::WithMatchField(const std::string& match_field) {
    SetMatchField(match_field);
    return *this;
}

const std::string&
GrepRequest::RLSPrincipal() const {
    return rls_principal_;
}

void
GrepRequest::SetRLSPrincipal(const std::string& principal) {
    rls_principal_ = principal;
}

GrepRequest&
GrepRequest::WithRLSPrincipal(const std::string& principal) {
    SetRLSPrincipal(principal);
    return *this;
}

bool
GrepRequest::SkipRLS() const {
    return skip_rls_;
}

void
GrepRequest::SetSkipRLS(bool skip_rls) {
    skip_rls_ = skip_rls;
}

GrepRequest&
GrepRequest::WithSkipRLS(bool skip_rls) {
    SetSkipRLS(skip_rls);
    return *this;
}

Status
GrepRequest::Validate() const {
    if (collection_name_.empty()) {
        return {StatusCode::INVALID_ARGUMENT, "Grep collection name cannot be empty"};
    }
    if (Trim(text_field_).empty()) {
        return {StatusCode::INVALID_ARGUMENT, "Grep text_field cannot be empty"};
    }
    if (args_.empty()) {
        return {StatusCode::INVALID_ARGUMENT, "Grep args cannot be empty"};
    }
    if (Trim(match_field_).empty()) {
        return {StatusCode::INVALID_ARGUMENT, "Grep match_field cannot be empty"};
    }
    if (match_field_ == "_original_idx") {
        return {StatusCode::INVALID_ARGUMENT, "Grep match_field cannot use the reserved name: _original_idx"};
    }
    return Status::OK();
}

QueryRequest
GrepRequest::ToQueryRequest() const {
    FunctionChain chain(FunctionChainStage::QUERY_SCAN, "grep");
    chain.Grep(text_field_, args_, match_field_);

    QueryRequest request;
    request.WithCollectionName(collection_name_);
    if (!database_name_.empty()) {
        request.SetDatabaseName(database_name_);
    }
    request.SetPartitionNames(std::set<std::string>(partition_names_));
    if (!filter_.empty()) {
        request.SetFilter(filter_);
    }
    if (!filter_templates_.empty()) {
        request.SetFilterTemplates(std::unordered_map<std::string, nlohmann::json>(filter_templates_));
    }
    request.SetOutputFields(std::set<std::string>(output_fields_));
    request.SetLimit(limit_);
    request.SetOffset(offset_);
    request.SetIgnoreGrowing(ignore_growing_);
    if (!timezone_.empty()) {
        request.SetTimezone(timezone_);
    }
    if (consistency_level_ != ConsistencyLevel::NONE) {
        request.SetConsistencyLevel(consistency_level_);
    }
    if (!rls_principal_.empty()) {
        request.SetRLSPrincipal(rls_principal_);
    }
    request.SetSkipRLS(skip_rls_);
    request.SetFunctionChains({std::move(chain)});
    return request;
}

}  // namespace milvus
