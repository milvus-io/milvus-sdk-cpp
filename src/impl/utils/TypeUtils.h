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

#include <unordered_map>

#include "milvus.pb.h"
#include "milvus/Status.h"
#include "milvus/response/cdc/DumpMessagesTypes.h"
#include "milvus/types/CollectionDesc.h"
#include "milvus/types/CollectionSchema.h"
#include "milvus/types/ConsistencyLevel.h"
#include "milvus/types/FieldData.h"
#include "milvus/types/FieldPartialUpdateOp.h"
#include "milvus/types/FileResourceInfo.h"
#include "milvus/types/FunctionChain.h"
#include "milvus/types/FunctionScore.h"
#include "milvus/types/IDArray.h"
#include "milvus/types/IndexState.h"
#include "milvus/types/IndexType.h"
#include "milvus/types/LoadState.h"
#include "milvus/types/MetricType.h"
#include "milvus/types/RefreshExternalCollectionJobInfo.h"
#include "milvus/types/RefreshExternalCollectionState.h"
#include "milvus/types/ReplicateConfiguration.h"
#include "milvus/types/ResourceGroupConfig.h"
#include "milvus/types/RestoreSnapshotJobInfo.h"
#include "milvus/types/RestoreSnapshotState.h"
#include "milvus/types/SearchResults.h"
#include "milvus/types/SegmentInfo.h"
#include "milvus/types/WriteCondition.h"

namespace milvus {

proto::schema::DataType
DataTypeCast(DataType type);

DataType
DataTypeCast(proto::schema::DataType type);

proto::schema::FunctionType
FunctionTypeCast(FunctionType type);

proto::schema::FieldPartialUpdateOp::OpType
FieldPartialUpdateOpTypeCast(FieldPartialUpdateOp::OpType type);

proto::milvus::WriteCondition::Op
WriteConditionOpCast(WriteCondition::Op op);

proto::milvus::WriteCondition::MissingRowPolicy
WriteConditionMissingRowPolicyCast(WriteCondition::MissingRowPolicy on_missing);

FunctionType
FunctionTypeCast(proto::schema::FunctionType type);

DataType
DataTypeCast(proto::schema::DataType type);

MetricType
MetricTypeCast(const std::string& type);

IndexType
IndexTypeCast(const std::string& type);

LoadState
LoadStateCast(proto::common::LoadState state);

RestoreSnapshotStateCode
RestoreSnapshotStateCast(proto::milvus::RestoreSnapshotState state);

RefreshExternalCollectionStateCode
RefreshExternalCollectionStateCast(proto::milvus::RefreshExternalCollectionState state);

RestoreSnapshotJobInfo
ConvertRestoreSnapshotJobInfo(const proto::milvus::RestoreSnapshotInfo& rpc_info);

Status
ConvertRefreshExternalCollectionJobInfo(const proto::milvus::RefreshExternalCollectionJobInfo& rpc_info,
                                        RefreshExternalCollectionJobInfo& info);

FileResourceInfo
ConvertFileResourceInfo(const proto::milvus::FileResourceInfo& rpc_info);

void
ConvertValueFieldSchema(const proto::schema::ValueField& value_field, DataType type, nlohmann::json& val);

void
ConvertFieldSchema(const proto::schema::FieldSchema& proto_schema, FieldSchema& schema);

void
ConvertStructFieldSchema(const proto::schema::StructArrayFieldSchema& proto_schema, StructFieldSchema& field_schema);

void
ConvertFunctionSchema(const proto::schema::FunctionSchema& proto_function, FunctionPtr& function_schema);

Status
ConvertCollectionSchema(const proto::schema::CollectionSchema& proto_schema, CollectionSchema& schema);

Status
ConvertDescribeCollectionResponse(const proto::milvus::DescribeCollectionResponse& rpc_response,
                                  CollectionDesc& collection_desc);

Status
CheckDefaultValue(const FieldSchema& schema);

void
ConvertValueFieldSchema(const nlohmann::json& val, DataType type, proto::schema::ValueField& value_field);

void
ConvertFieldSchema(const FieldSchema& schema, proto::schema::FieldSchema& proto_schema);

void
ConvertStructFieldSchema(const StructFieldSchema& schema, proto::schema::StructArrayFieldSchema& proto_schema);

void
ConvertFunctionSchema(const FunctionPtr& function_schema, proto::schema::FunctionSchema& proto_function);

/**
 * @brief Strip the `struct[` / `]` bracket prefix from a struct sub-field name.
 *
 * Sub-fields added later via add_collection_field keep the bracketed name ("clips[note]")
 * on the wire and in the stored schema, while create-time sub-fields are already plain. The
 * strip returns the plain name when field_name is "struct[sub]"; any other name is returned
 * unchanged, matching pymilvus.
 * @param [in] struct_name the parent struct field name.
 * @param [in] field_name the sub-field name (plain or bracketed).
 * @return the plain sub-field name.
 */
std::string
StripStructSubFieldName(const std::string& struct_name, const std::string& field_name);

/**
 * @brief Validate a struct sub-field's element-nullability rules on the create and add paths.
 *
 * element_nullable requires a nested Array sub-field; a nested Array sub-field requires an
 * inner max_capacity and a scalar leaf element type; sparse vectors are rejected here
 * (aligned with pymilvus StructFieldSchema._check_fields). JSON/GEOMETRY/TIMESTAMPTZ
 * sub-fields pass this validation and are rejected later at DML encode time.
 * @param [in] sub_field the sub-field schema.
 * @return the validation status.
 */
Status
ValidateStructSubFieldSchema(const FieldSchema& sub_field);

/**
 * @brief Detect whether a field name is a struct sub-field path (e.g. "clips[lang]").
 * @param [in] field_name the field name.
 * @return true if the name follows the struct[subfield] bracket pattern.
 */
bool
IsStructSubFieldPath(const std::string& field_name);

/**
 * @brief Serialize a struct sub-field for an add-collection-field request.
 *
 * The parent struct is resolved by the server from the bracket name; row nullability
 * and outer capacity are inherited, so they are not serialized here.
 * @param [in] field the SDK sub-field schema.
 * @param [out] proto_field the proto sub-field schema.
 */
void
ConvertAddStructSubFieldSchema(const FieldSchema& field, proto::schema::FieldSchema& proto_field);

void
ConvertFunctionScore(const FunctionScorePtr& function_score, proto::schema::FunctionScore& proto_score);

Status
ConvertFunctionChain(const FunctionChain& function_chain, proto::schema::FunctionChain& proto_chain);

void
ConvertCollectionSchema(const CollectionSchema& schema, proto::schema::CollectionSchema& proto_schema);

SegmentState
SegmentStateCast(proto::common::SegmentState state);

proto::common::SegmentState
SegmentStateCast(SegmentState state);

SegmentLevel
SegmentLevelCast(proto::common::SegmentLevel level);

proto::common::SegmentLevel
SegmentLevelCast(SegmentLevel level);

IndexStateCode
IndexStateCast(proto::common::IndexState state);

bool
IsVectorType(DataType type);

std::string
Base64Encode(const std::string& val);

proto::common::ConsistencyLevel
ConsistencyLevelCast(const ConsistencyLevel& level);

ConsistencyLevel
ConsistencyLevelCast(const proto::common::ConsistencyLevel& level);

void
ConvertResourceGroupConfig(const ResourceGroupConfig& config, proto::rg::ResourceGroupConfig* rpc_config);

void
ConvertResourceGroupConfig(const proto::rg::ResourceGroupConfig& rpc_config, ResourceGroupConfig& config);

void
ConvertReplicateConfiguration(const ReplicateConfiguration& configuration,
                              proto::common::ReplicateConfiguration* rpc_config);

void
ConvertReplicateConfiguration(const proto::common::ReplicateConfiguration& rpc_config,
                              ReplicateConfiguration& configuration);

void
ConvertReplicateCheckpoint(const proto::common::ReplicateCheckpoint& rpc_checkpoint, ReplicateCheckpoint& checkpoint);

void
ConvertImmutableMessage(const proto::common::ImmutableMessage& rpc_message, DumpedMessage& message);

bool
IsValidTemplate(const nlohmann::json& filter_template);

}  // namespace milvus
