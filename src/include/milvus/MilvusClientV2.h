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

#include <functional>

#include "ClientRequestContext.h"
#include "ClientTelemetry.h"
#include "MilvusClientV2Session.h"
#include "Status.h"
#include "milvus/BulkImport.h"
#include "milvus/Export.h"
#include "milvus/utils/CacheConfig.h"
#include "milvus/utils/FP16.h"
#include "request/alias/AlterAliasRequest.h"
#include "request/alias/CreateAliasRequest.h"
#include "request/alias/DescribeAliasRequest.h"
#include "request/alias/DropAliasRequest.h"
#include "request/alias/ListAliasesRequest.h"
#include "request/cdc/DumpMessagesRequest.h"
#include "request/cdc/GetReplicateConfigurationRequest.h"
#include "request/cdc/GetReplicateInfoRequest.h"
#include "request/cdc/UpdateReplicateConfigurationRequest.h"
#include "request/collection/AddCollectionFieldRequest.h"
#include "request/collection/AddCollectionFunctionRequest.h"
#include "request/collection/AddCollectionStructFieldRequest.h"
#include "request/collection/AddFunctionFieldRequest.h"
#include "request/collection/AlterCollectionFieldPropertiesRequest.h"
#include "request/collection/AlterCollectionFunctionRequest.h"
#include "request/collection/AlterCollectionPropertiesRequest.h"
#include "request/collection/BatchDescribeCollectionsRequest.h"
#include "request/collection/CreateCollectionRequest.h"
#include "request/collection/CreateSimpleCollectionRequest.h"
#include "request/collection/DescribeCollectionRequest.h"
#include "request/collection/DescribeReplicasRequest.h"
#include "request/collection/DropCollectionFieldPropertiesRequest.h"
#include "request/collection/DropCollectionFieldRequest.h"
#include "request/collection/DropCollectionFunctionRequest.h"
#include "request/collection/DropCollectionPropertiesRequest.h"
#include "request/collection/DropCollectionRequest.h"
#include "request/collection/DropFunctionFieldRequest.h"
#include "request/collection/GetCollectionStatsRequest.h"
#include "request/collection/GetLoadStateRequest.h"
#include "request/collection/HasCollectionRequest.h"
#include "request/collection/ListCollectionsRequest.h"
#include "request/collection/LoadCollectionRequest.h"
#include "request/collection/RefreshLoadRequest.h"
#include "request/collection/ReleaseCollectionRequest.h"
#include "request/collection/RenameCollectionRequest.h"
#include "request/collection/TruncateCollectionRequest.h"
#include "request/database/AlterDatabasePropertiesRequest.h"
#include "request/database/CreateDatabaseRequest.h"
#include "request/database/DescribeDatabaseRequest.h"
#include "request/database/DropDatabasePropertiesRequest.h"
#include "request/database/DropDatabaseRequest.h"
#include "request/database/ListDatabasesRequest.h"
#include "request/dml/DeleteRequest.h"
#include "request/dml/InsertRequest.h"
#include "request/dml/UpsertRequest.h"
#include "request/dql/ExecuteDqlRequest.h"
#include "request/dql/GetRequest.h"
#include "request/dql/GrepRequest.h"
#include "request/dql/HybridSearchRequest.h"
#include "request/dql/QueryIteratorRequest.h"
#include "request/dql/QueryRequest.h"
#include "request/dql/SearchIteratorRequest.h"
#include "request/dql/SearchRequest.h"
#include "request/index/AlterIndexPropertiesRequest.h"
#include "request/index/CreateIndexRequest.h"
#include "request/index/DescribeIndexRequest.h"
#include "request/index/DropIndexPropertiesRequest.h"
#include "request/index/DropIndexRequest.h"
#include "request/index/ListIndexesRequest.h"
#include "request/partition/CreatePartitionRequest.h"
#include "request/partition/DropPartitionRequest.h"
#include "request/partition/GetPartitionStatsRequest.h"
#include "request/partition/HasPartitionRequest.h"
#include "request/partition/ListPartitionsRequest.h"
#include "request/partition/LoadPartitionsRequest.h"
#include "request/partition/ReleasePartitionsRequest.h"
#include "request/rbac/AlterRoleRequest.h"
#include "request/rbac/CreateRoleRequest.h"
#include "request/rbac/CreateUserRequest.h"
#include "request/rbac/DescribeRoleRequest.h"
#include "request/rbac/DropRoleRequest.h"
#include "request/rbac/ListPrivilegeGroupsRequest.h"
#include "request/rbac/ListRolesRequest.h"
#include "request/rbac/ListUsersRequest.h"
#include "request/rbac/PrivilegeGroupRequest.h"
#include "request/rbac/PrivilegeRequest.h"
#include "request/rbac/PrivilegeV2Request.h"
#include "request/rbac/PrivilegesOfGroupRequest.h"
#include "request/rbac/RoleUserRequest.h"
#include "request/rbac/UpdatePasswordRequest.h"
#include "request/rbac/UpdateUserRequest.h"
#include "request/rbac/UserRequest.h"
#include "request/resourcegroup/CreateResourceGroupRequest.h"
#include "request/resourcegroup/ListResourceGroupsRequest.h"
#include "request/resourcegroup/ResourceGroupRequest.h"
#include "request/resourcegroup/TransferNodeRequest.h"
#include "request/resourcegroup/TransferReplicaRequest.h"
#include "request/resourcegroup/UpdateResourceGroupsRequest.h"
#include "request/rls/DeleteRLSPrincipalTagsRequest.h"
#include "request/rls/DropRowPolicyRequest.h"
#include "request/rls/GetRLSPrincipalTagsRequest.h"
#include "request/rls/ListRLSPrincipalsRequest.h"
#include "request/rls/ListRowPoliciesRequest.h"
#include "request/rls/RowPolicyRequest.h"
#include "request/rls/SetRLSPrincipalTagsRequest.h"
#include "request/snapshot/CreateSnapshotRequest.h"
#include "request/snapshot/DescribeSnapshotRequest.h"
#include "request/snapshot/DropSnapshotRequest.h"
#include "request/snapshot/GetRestoreSnapshotStateRequest.h"
#include "request/snapshot/ListRestoreSnapshotJobsRequest.h"
#include "request/snapshot/ListSnapshotsRequest.h"
#include "request/snapshot/PinSnapshotDataRequest.h"
#include "request/snapshot/RestoreSnapshotRequest.h"
#include "request/snapshot/UnpinSnapshotDataRequest.h"
#include "request/utility/CancelRequestsRequest.h"
#include "request/utility/CheckHealthRequest.h"
#include "request/utility/CompactRequest.h"
#include "request/utility/FileResourceRequest.h"
#include "request/utility/FlushAllRequest.h"
#include "request/utility/FlushRequest.h"
#include "request/utility/GetCompactionRequest.h"
#include "request/utility/GetFlushAllStateRequest.h"
#include "request/utility/GetRefreshExternalCollectionProgressRequest.h"
#include "request/utility/GetServerVersionRequest.h"
#include "request/utility/ListCompactionTasksRequest.h"
#include "request/utility/ListRefreshExternalCollectionJobsRequest.h"
#include "request/utility/ListRunningRequestsRequest.h"
#include "request/utility/ListSegmentsRequest.h"
#include "request/utility/OptimizeRequest.h"
#include "request/utility/RefreshExternalCollectionRequest.h"
#include "request/utility/RunAnalyzerRequest.h"
#include "response/alias/DescribeAliasResponse.h"
#include "response/alias/ListAliasesResponse.h"
#include "response/cdc/DumpMessagesTypes.h"
#include "response/cdc/GetReplicateConfigurationResponse.h"
#include "response/cdc/GetReplicateInfoResponse.h"
#include "response/collection/BatchDescribeCollectionsResponse.h"
#include "response/collection/DescribeCollectionResponse.h"
#include "response/collection/DescribeReplicasResponse.h"
#include "response/collection/GetCollectionStatsResponse.h"
#include "response/collection/GetLoadStateResponse.h"
#include "response/collection/HasCollectionResponse.h"
#include "response/collection/ListCollectionsResponse.h"
#include "response/database/DescribeDatabaseResponse.h"
#include "response/database/ListDatabasesResponse.h"
#include "response/dml/DmlResponse.h"
#include "response/dql/ExecuteDqlResponse.h"
#include "response/dql/QueryResponse.h"
#include "response/dql/SearchResponse.h"
#include "response/index/DescribeIndexResponse.h"
#include "response/index/ListIndexesResponse.h"
#include "response/partition/GetPartitionStatsResponse.h"
#include "response/partition/HasPartitionResponse.h"
#include "response/partition/ListPartitionsResponse.h"
#include "response/rbac/DescribeRoleResponse.h"
#include "response/rbac/DescribeUserResponse.h"
#include "response/rbac/ListPrivilegeGroupsResponse.h"
#include "response/rbac/ListRolesResponse.h"
#include "response/rbac/ListUsersResponse.h"
#include "response/resourcegroup/DescribeResourceGroupResponse.h"
#include "response/resourcegroup/ListResourceGroupsResponse.h"
#include "response/rls/GetRLSPrincipalTagsResponse.h"
#include "response/rls/ListRLSPrincipalsResponse.h"
#include "response/rls/ListRowPoliciesResponse.h"
#include "response/snapshot/DescribeSnapshotResponse.h"
#include "response/snapshot/GetRestoreSnapshotStateResponse.h"
#include "response/snapshot/ListRestoreSnapshotJobsResponse.h"
#include "response/snapshot/ListSnapshotsResponse.h"
#include "response/snapshot/PinSnapshotDataResponse.h"
#include "response/snapshot/RestoreSnapshotResponse.h"
#include "response/utility/CancelRequestsResponse.h"
#include "response/utility/CheckHealthResponse.h"
#include "response/utility/CompactResponse.h"
#include "response/utility/FlushAllResponse.h"
#include "response/utility/GetCompactionPlansResponse.h"
#include "response/utility/GetCompactionStateResponse.h"
#include "response/utility/GetFlushAllStateResponse.h"
#include "response/utility/GetRefreshExternalCollectionProgressResponse.h"
#include "response/utility/GetServerVersionResponse.h"
#include "response/utility/ListFileResourcesResponse.h"
#include "response/utility/ListRefreshExternalCollectionJobsResponse.h"
#include "response/utility/ListRunningRequestsResponse.h"
#include "response/utility/ListSegmentsResponse.h"
#include "response/utility/OptimizeResponse.h"
#include "response/utility/RefreshExternalCollectionResponse.h"
#include "response/utility/RunAnalyzerResponse.h"
#include "types/ConnectParam.h"
#include "types/Constants.h"
#include "types/Iterator.h"
#include "types/OptimizeTask.h"
#include "types/RetryParam.h"
#include "types/RoaringBitmap.h"
#include "types/RowPolicy.h"
#include "types/RowPolicyAction.h"
#include "types/RowPolicyType.h"
#include "types/RunningRequestInfo.h"
#include "types/RunningRequestNodeResult.h"
#include "types/WriteCondition.h"
/**
 *  @brief namespace milvus
 */
namespace milvus {

/**
 * @brief Milvus client abstract class, provide Create() method to create an implementation instance.
 *
 * @par Thread safety
 * After Connect() succeeds, RPC methods may be called concurrently on the same client, subject to the following
 * restrictions:
 * - Concurrent DML and DQL calls are supported when their input, output, and iterator objects are not modified by
 *   another thread. Visibility between concurrent operations follows the requested consistency level; wait for a DML
 *   call to complete before requiring a later DQL call to observe it.
 * - DDL operations that change a database, collection identity, schema, or alias must be serialized with DML and DQL
 *   calls targeting the affected objects. Results are not guaranteed when these operations overlap.
 * - Connection lifecycle methods, including Connect(), Disconnect(), and UseDatabase(), must be serialized with all
 *   other operations. Do not call them, or destroy the client, while RPCs are in flight.
 * @par Example
 * @code
 * // Connect to a Milvus deployment.
 * auto client = milvus::MilvusClientV2::Create();
 * if (!client->Connect(milvus::ConnectParam{"localhost", 19530}).IsOk()) {
 *     return;
 * }
 *
 * // Create a simple collection with one 8-dimension vector field.
 * client->CreateCollection(milvus::CreateSimpleCollectionRequest()
 *                              .WithCollectionName("demo")
 *                              .WithDimension(8)
 *                              .WithMetricType(milvus::MetricType::COSINE));
 *
 * // Insert two rows expressed as JSON objects.
 * milvus::InsertResponse insert_resp;
 * milvus::InsertRequest insert;
 * insert.WithCollectionName("demo")
 *     .AddRowData({{ "id", 1 }, { "vector", std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f} }})
 *     .AddRowData({{ "id", 2 }, { "vector", std::vector<float>{0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f} }});
 * client->Insert(insert, insert_resp);
 *
 * // Search for the top-3 most similar vectors.
 * milvus::SearchResponse search_resp;
 * milvus::SearchRequest search;
 * search.WithCollectionName("demo").WithLimit(3).WithOutputFields({"id"});
 * search.AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f});
 * auto status = client->Search(search, search_resp);
 * @endcode
 */
class MILVUS_SDK_API MilvusClientV2 {
 public:
    virtual ~MilvusClientV2() = default;

    /**
     * @brief Create a MilvusClientV2 instance.
     *
     * @return std::shared_ptr<MilvusClientV2>
     */
    static std::shared_ptr<MilvusClientV2>
    Create();

    /**
     * @brief Connect to Milvus server.
     *
     * @param [in] connect_param server address and port
     * @retval StatusCode::CLIENT_BUSY another connection lifecycle change is in progress; the operation may be retried
     * @return Status operation successfully or not
     */
    virtual Status
    Connect(const ConnectParam& connect_param) = 0;

    /**
     * @brief Close connections between client and server.
     *
     * @retval StatusCode::CLIENT_BUSY another connection lifecycle change is in progress; the operation may be retried
     * @return Status operation successfully or not
     */
    virtual Status
    Disconnect() = 0;

    /**
     * @brief Change timeout value in milliseconds for each RPC call.
     *
     * @retval StatusCode::CLIENT_BUSY another connection lifecycle change is in progress; the operation may be retried
     * @param [in] timeout_ms the timeout ms.
     */
    virtual Status
    SetRpcDeadlineMs(uint64_t timeout_ms) = 0;

    /**
     * @brief Reset retry rules for each RPC call.
     *
     *  @param [in] retry_param retry rules
     * @retval StatusCode::CLIENT_BUSY another connection lifecycle change is in progress; the operation may be retried
     */
    virtual Status
    SetRetryParam(const RetryParam& retry_param) = 0;

    /**
     * @brief Get the Milvus server version.
     *
     * @param [out] version version string
     * @return Status operation successfully or not
     *
     */
    virtual Status
    GetServerVersion(std::string& version) = 0;

    /**
     * @brief Get the Milvus server version.
     *
     * When the request Detail() is true, the response also carries the build time,
     * git commit, Go version and deploy mode of the server.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     *
     */
    virtual Status
    GetServerVersionV2(const GetServerVersionRequest& request, GetServerVersionResponse& response) = 0;

    /**
     * @brief Get SDK version.
     *
     * @param [out] version version string
     * @return Status operation successfully or not
     *
     */
    virtual Status
    GetSDKVersion(std::string& version) = 0;

    /**
     * @brief Check the health of the server.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    CheckHealth(const CheckHealthRequest& request, CheckHealthResponse& response) = 0;

    /**
     * @brief Create a collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateCollection(const CreateCollectionRequest& request) = 0;

    /**
     * @brief Create a simple collection with a primary field and a vector field.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateCollection(const CreateSimpleCollectionRequest& request) = 0;

    /**
     * @brief Check existence of a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    HasCollection(const HasCollectionRequest& request, HasCollectionResponse& response) = 0;

    /**
     * @brief Drop a collection, with all its partitions, index and segments.
     *
     * @param [in] request input parameters
     */
    virtual Status
    DropCollection(const DropCollectionRequest& request) = 0;

    /**
     * @brief Truncate a collection, removing all data while keeping the collection structure.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    TruncateCollection(const TruncateCollectionRequest& request) = 0;

    /**
     * @brief Load collection data into CPU memory of query node.
     * In synchronous mode, this API checks the collection's loading progress and waits until the collection is
     * completely loaded into query nodes. Otherwise, it returns immediately.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    LoadCollection(const LoadCollectionRequest& request) = 0;

    /**
     * @brief Refresh loaded collection data in query node.
     * This API loads newly generated segments without changing the collection load options.
     * If the request is sync mode, this API waits until the refresh is complete.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RefreshLoad(const RefreshLoadRequest& request) = 0;

    /**
     * @brief Release collection data from query node.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    ReleaseCollection(const ReleaseCollectionRequest& request) = 0;

    /**
     * @brief Get collection description, including its schema and properties.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeCollection(const DescribeCollectionRequest& request, DescribeCollectionResponse& response) = 0;

    /**
     * @brief Describe multiple collections.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    BatchDescribeCollections(const BatchDescribeCollectionsRequest& request,
                             BatchDescribeCollectionsResponse& response) = 0;

    /**
     * @brief Describe replicas of a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeReplicas(const DescribeReplicasRequest& request, DescribeReplicasResponse& response) = 0;

    /**
     * @brief Rename a collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RenameCollection(const RenameCollectionRequest& request) = 0;

    /**
     * @brief Get collection statistics. Currently, only the row count is returned.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetCollectionStats(const GetCollectionStatsRequest& request, GetCollectionStatsResponse& response) = 0;

    /**
     * @brief List all collections brief information.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListCollections(const ListCollectionsRequest& request, ListCollectionsResponse& response) = 0;

    /**
     * @brief Get load state of collection or partitions.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetLoadState(const GetLoadStateRequest& request, GetLoadStateResponse& response) = 0;

    /**
     * @brief Alter a collection's properties.
     * Read the doc for more info: https://milvus.io/docs/modify-collection.md#Set-Collection-Properties
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AlterCollectionProperties(const AlterCollectionPropertiesRequest& request) = 0;

    /**
     * @brief Drop a collection's properties.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropCollectionProperties(const DropCollectionPropertiesRequest& request) = 0;

    /**
     * @brief Alter a field's properties.
     * Read the doc for more info: https://milvus.io/docs/alter-collection-field.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AlterCollectionFieldProperties(const AlterCollectionFieldPropertiesRequest& request) = 0;

    /**
     * @brief Drop a field's properties.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropCollectionFieldProperties(const DropCollectionFieldPropertiesRequest& request) = 0;

    /**
     * @brief Add a field to an existing collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AddCollectionField(const AddCollectionFieldRequest& request) = 0;

    /**
     * @brief Drop a field from an existing collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropCollectionField(const DropCollectionFieldRequest& request) = 0;

    /**
     * @brief Add a struct field to an existing collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AddCollectionStructField(const AddCollectionStructFieldRequest& request) = 0;

    /**
     * @brief Add a function to an existing collection.
     * @deprecated Use AddFunctionField() to add the function together with a new output field and bound index.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    [[deprecated("Use AddFunctionField() instead")]] virtual Status
    AddCollectionFunction(const AddCollectionFunctionRequest& request) = 0;

    /**
     * @brief Add a BM25 sparse-vector or MinHash binary-vector function-backed field to an existing collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AddFunctionField(const AddFunctionFieldRequest& request) = 0;

    /**
     * @brief Alter a function of an existing collection. The function name
     * (taken from the Function object) identifies which function to alter.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AlterCollectionFunction(const AlterCollectionFunctionRequest& request) = 0;

    /**
     * @brief Drop a function of an existing collection.
     * @deprecated Use DropFunctionField() to drop the function together with its output field and bound index.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    [[deprecated("Use DropFunctionField() instead; it also drops the output field and bound index")]] virtual Status
    DropCollectionFunction(const DropCollectionFunctionRequest& request) = 0;

    /**
     * @brief Drop a function from an existing collection together with its generated output fields.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropFunctionField(const DropFunctionFieldRequest& request) = 0;

    /**
     * @brief Create a partition in a collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreatePartition(const CreatePartitionRequest& request) = 0;

    /**
     * @brief Drop a partition, with its index and segments.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropPartition(const DropPartitionRequest& request) = 0;

    /**
     * @brief Check existence of a partition.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    HasPartition(const HasPartitionRequest& request, HasPartitionResponse& response) = 0;

    /**
     * @brief Load specific partitions of a collection into query nodes.
     * In synchronous mode, this API checks the partitions' loading progress and waits until all partitions are
     * completely loaded into query nodes. Otherwise,
     * it will return immediately.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    LoadPartitions(const LoadPartitionsRequest& request) = 0;

    /**
     * @brief Release specific partitions of a collection from query nodes.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    ReleasePartitions(const ReleasePartitionsRequest& request) = 0;

    /**
     * @brief Get partition statistics. Currently, only the row count is returned.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetPartitionStatistics(const GetPartitionStatsRequest& request, GetPartitionStatsResponse& response) = 0;

    /**
     * @brief List partitions of a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListPartitions(const ListPartitionsRequest& request, ListPartitionsResponse& response) = 0;

    /**
     * @brief Create an alias for a collection. Alias can be used in search or query to replace the collection name.
     * For more information: https://wiki.lfaidata.foundation/display/MIL/MEP+10+--+Support+Collection+Alias
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateAlias(const CreateAliasRequest& request) = 0;

    /**
     * @brief Drop an alias.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropAlias(const DropAliasRequest& request) = 0;

    /**
     * @brief Change an alias from a collection to another.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AlterAlias(const AlterAliasRequest& request) = 0;

    /**
     * @brief Describe an alias.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeAlias(const DescribeAliasRequest& request, DescribeAliasResponse& response) = 0;

    /**
     * @brief List all aliases of a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListAliases(const ListAliasesRequest& request, ListAliasesResponse& response) = 0;

    /**
     * @brief Switch connection to another database.
     *
     * @param [in] db_name name of the database
     * @retval StatusCode::CLIENT_BUSY another connection lifecycle change is in progress; the operation may be retried
     * @return Status operation successfully or not
     */
    virtual Status
    UseDatabase(const std::string& db_name) = 0;

    /**
     * @brief Get current used database name of the MilvusClient.
     * This API is useful in multi-database scenarios.
     *
     * @param [out] db_name name of the current used database
     * @return Status operation successfully or not
     */
    virtual Status
    CurrentUsedDatabase(std::string& db_name) = 0;

    /**
     * @brief Create a new database.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateDatabase(const CreateDatabaseRequest& request) = 0;

    /**
     * @brief Drop a database.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropDatabase(const DropDatabaseRequest& request) = 0;

    /**
     * @brief List all databases.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListDatabases(const ListDatabasesRequest& request, ListDatabasesResponse& response) = 0;

    /**
     * @brief Alter a database's properties.
     * Available properties of database are listed here:
     * https://milvus.io/docs/manage_databases.md#Manage-database-properties
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AlterDatabaseProperties(const AlterDatabasePropertiesRequest& request) = 0;

    /**
     * @brief Drop a database's properties.
     * Available properties of database are listed here:
     * https://milvus.io/docs/manage_databases.md#Manage-database-properties
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropDatabaseProperties(const DropDatabasePropertiesRequest& request) = 0;

    /**
     * @brief Describe a database, including its properties.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeDatabase(const DescribeDatabaseRequest& request, DescribeDatabaseResponse& response) = 0;

    /**
     * @brief Create indexes on vector or scalar fields. You can specify multiple indexes in one call.
     * Read the doc for more info: https://milvus.io/docs/index-explained.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateIndex(const CreateIndexRequest& request) = 0;

    /**
     * @brief Get index descriptions and parameters.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeIndex(const DescribeIndexRequest& request, DescribeIndexResponse& response) = 0;

    /**
     * @brief Get index names of a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListIndexes(const ListIndexesRequest& request, ListIndexesResponse& response) = 0;

    /**
     * @brief Drop index of a field.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropIndex(const DropIndexRequest& request) = 0;

    /**
     * @brief Alter an index's properties.
     * Read the doc for more info: https://milvus.io/docs/mmap.md#Index-specific-mmap-settings
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AlterIndexProperties(const AlterIndexPropertiesRequest& request) = 0;

    /**
     * @brief Drop an index's properties.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropIndexProperties(const DropIndexPropertiesRequest& request) = 0;

    /**
     * @brief Insert data into a collection.You can input column-based data or row-based data.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Insert(const InsertRequest& request, InsertResponse& response) = 0;

    /**
     * @brief Upsert entities of a collection.You can input column-based data or row-based data.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Upsert(const UpsertRequest& request, UpsertResponse& response) = 0;

    /**
     * @brief Delete entities by filtering expression or ID array.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Delete(const DeleteRequest& request, DeleteResponse& response) = 0;

    /**
     * @brief Search a collection based on the given parameters and return results.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Search(const SearchRequest& request, SearchResponse& response) = 0;

    /**
     * @brief Get SearchIterator object based on scalar field(s) by filtering expression.
     * Don't disconnect the MilvusClientV2 when the iterator is in using.
     * Note that the order of the returned entities cannot be guaranteed.
     * Read the doc for more info: https://milvus.io/docs/with-iterators.md
     *
     * @param [in] request input parameters, the input is not const because this interface internally need to
     * assign the primary key field name to request.
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    SearchIterator(SearchIteratorRequest& request, SearchIteratorPtr& response) = 0;

    /**
     * @brief Hybrid search a collection based on the given parameters and return results.
     * Read the doc for more info: https://milvus.io/docs/multi-vector-search.md
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    HybridSearch(const HybridSearchRequest& request, HybridSearchResponse& response) = 0;

    /**
     * @brief Execute an ordered batch of independent read-only search requests in a single RPC.
     *
     * Each item may target a different database and collection. The results are returned in
     * the same order as the input requests.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ExecuteDql(const ExecuteDqlRequest& request, ExecuteDqlResponse& response) = 0;

    /**
     * @brief Query with a set of criteria, and results in a list of records that match the query exactly.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Query(const QueryRequest& request, QueryResponse& response) = 0;

    /**
     * @brief Match a VarChar/Text field using a QueryScan grep chain.
     *
     * Greps the target text field with rg-style arguments through ordinary query
     * semantics. Each returned row carries a column named by GrepRequest::MatchField()
     * with the matching-line details (content, line_number, line_start_offset,
     * starts, ends). Requires a server supporting QueryScan; older servers may ignore
     * the chain.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Grep(const GrepRequest& request, QueryResponse& response) = 0;

    /**
     * @brief Query with primary keys, and results in a list of records.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Get(const GetRequest& request, GetResponse& response) = 0;

    /**
     * @brief Get QueryIterator object based on scalar field(s) by filtering expression.
     * Don't disconnect the MilvusClientV2 when the iterator is in using.
     * Read the doc for more info: https://milvus.io/docs/get-and-scalar-query.md#Use-QueryIterator
     *
     * @param [in] request input parameters, the input is not const because this interface internally need to
     * assign the primary key field name to request.
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    QueryIterator(QueryIteratorRequest& request, QueryIteratorPtr& response) = 0;

    /**
     * @brief Run analyzer. Return result tokens of analysis.
     * Milvus server supports this interface from v2.5.11.
     * Read the doc for more info: https://milvus.io/docs/analyzer-overview.md
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    RunAnalyzer(const RunAnalyzerRequest& request, RunAnalyzerResponse& response) = 0;

    /**
     * @brief Flush insert buffer data into storage.
     * If the FlushRequest.WaitFlushedMs is larger than zero, it will check related segments state in a loop,
     * to make sure the data persisted successfully.
     * Flush is a heavy operation, so it is not recommended to call it frequently. Allow the Milvus server to trigger
     * flush operations automatically.
     * By default, the call frequency of Flush() is limited by the Milvus server-side rate-limit configuration.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    Flush(const FlushRequest& request) = 0;

    /**
     * @brief Flush all insert buffer data into storage.
     * It will check flush-all state in a loop to make sure the data persisted successfully.
     * FlushAllRequest.WaitFlushedMs controls the wait timeout; zero means forever.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    FlushAll(const FlushAllRequest& request, FlushAllResponse& response) = 0;

    /**
     * @brief Get flush-all action state.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetFlushAllState(const GetFlushAllStateRequest& request, GetFlushAllStateResponse& response) = 0;

    /**
     * @brief Refresh an external collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    RefreshExternalCollection(const RefreshExternalCollectionRequest& request,
                              RefreshExternalCollectionResponse& response) = 0;

    /**
     * @brief Get refresh progress of an external collection job.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetRefreshExternalCollectionProgress(const GetRefreshExternalCollectionProgressRequest& request,
                                         GetRefreshExternalCollectionProgressResponse& response) = 0;

    /**
     * @brief List refresh jobs of external collections.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListRefreshExternalCollectionJobs(const ListRefreshExternalCollectionJobsRequest& request,
                                      ListRefreshExternalCollectionJobsResponse& response) = 0;

    /**
     * @brief Add a file resource.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AddFileResource(const AddFileResourceRequest& request) = 0;

    /**
     * @brief Remove a file resource.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RemoveFileResource(const RemoveFileResourceRequest& request) = 0;

    /**
     * @brief List file resources.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListFileResources(const ListFileResourcesRequest& request, ListFileResourcesResponse& response) = 0;

    /**
     * @brief Retrieve information of persisted segments from data nodes.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListPersistentSegments(const ListPersistentSegmentsRequest& request, ListPersistentSegmentsResponse& response) = 0;

    /**
     * @brief Retrieve information of loaded segments from query nodes.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListQuerySegments(const ListQuerySegmentsRequest& request, ListQuerySegmentsResponse& response) = 0;

    /**
     * @brief Manually trigger a compaction action.
     * Normally, user no need to call this API since milvus automatically triggers compactions internally.
     * It is mainly used for some maintenance or debug purpose.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    Compact(const CompactRequest& request, CompactResponse& response) = 0;

    /**
     * @brief Optimize collection segments with a Java-style task object.
     *
     * @param [in] request input parameters
     * @param [out] task optimization task
     * @return Status operation successfully or not
     */
    virtual Status
    Optimize(const OptimizeRequest& request, OptimizeTaskPtr& task) = 0;

    /**
     * @brief Get compaction action state.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetCompactionState(const GetCompactionStateRequest& request, GetCompactionStateResponse& response) = 0;

    /**
     * @brief Get plans of a compaction action.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetCompactionPlans(const GetCompactionPlansRequest& request, GetCompactionPlansResponse& response) = 0;

    /**
     * @brief List all compaction tasks still retained for a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListCompactionTasks(const ListCompactionTasksRequest& request, GetCompactionPlansResponse& response) = 0;

    /**
     * @brief List the Search, HybridSearch and Query requests running on every proxy.
     *
     * The filters are combined with AND; an unset filter does not constrain the result.
     * The call succeeds as long as at least one proxy answered; check
     * response.NodeResults() to tell a complete answer from a partial one.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListRunningRequests(const ListRunningRequestsRequest& request, ListRunningRequestsResponse& response) = 0;

    /**
     * @brief Cancel running requests by the ids returned by ListRunningRequests().
     *
     * An empty request id list is rejected with an invalid-argument status. Every requested
     * id is in exactly one of Canceled(), NotFound() and Undetermined() in the response.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    CancelRequests(const CancelRequestsRequest& request, CancelRequestsResponse& response) = 0;

    /**
     * @brief Create a snapshot for a collection.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateSnapshot(const CreateSnapshotRequest& request) = 0;

    /**
     * @brief Drop a snapshot.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropSnapshot(const DropSnapshotRequest& request) = 0;

    /**
     * @brief List snapshots.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListSnapshots(const ListSnapshotsRequest& request, ListSnapshotsResponse& response) = 0;

    /**
     * @brief Describe a snapshot.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeSnapshot(const DescribeSnapshotRequest& request, DescribeSnapshotResponse& response) = 0;

    /**
     * @brief Restore a snapshot to a new collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    RestoreSnapshot(const RestoreSnapshotRequest& request, RestoreSnapshotResponse& response) = 0;

    /**
     * @brief Get restore snapshot job state.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetRestoreSnapshotState(const GetRestoreSnapshotStateRequest& request,
                            GetRestoreSnapshotStateResponse& response) = 0;

    /**
     * @brief List restore snapshot jobs.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListRestoreSnapshotJobs(const ListRestoreSnapshotJobsRequest& request,
                            ListRestoreSnapshotJobsResponse& response) = 0;

    /**
     * @brief Pin snapshot data.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    PinSnapshotData(const PinSnapshotDataRequest& request, PinSnapshotDataResponse& response) = 0;

    /**
     * @brief Unpin snapshot data.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    UnpinSnapshotData(const UnpinSnapshotDataRequest& request) = 0;

    /**
     * @brief Get replicate configuration.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetReplicateConfiguration(const GetReplicateConfigurationRequest& request,
                              GetReplicateConfigurationResponse& response) = 0;

    /**
     * @brief Update replicate configuration.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    UpdateReplicateConfiguration(const UpdateReplicateConfigurationRequest& request) = 0;

    /**
     * @brief Get replicate information for a channel.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetReplicateInfo(const GetReplicateInfoRequest& request, GetReplicateInfoResponse& response) = 0;

    /**
     * @brief Dump messages from a Pulsar channel for debugging replication.
     *
     * @param [in] request dump messages request parameters.
     * @param [in] on_message callback invoked for each dumped message; return a non-OK Status to abort.
     * @return Status operation result.
     */
    virtual Status
    DumpMessages(const DumpMessagesRequest& request, const std::function<Status(const DumpedMessage&)>& on_message) = 0;

    /**
     * @brief Create a resource group. A resource group to physically isolate certain query nodes from others.
     * Read the doc for more info: https://milvus.io/docs/resource_group.md#Manage-Resource-Groups
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateResourceGroup(const CreateResourceGroupRequest& request) = 0;

    /**
     * @brief Drop a resource group.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropResourceGroup(const DropResourceGroupRequest& request) = 0;

    /**
     * @brief Update resource groups.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    UpdateResourceGroups(const UpdateResourceGroupsRequest& request) = 0;

    /**
     * @brief Transfer query nodes to another resource groups.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    TransferNode(const TransferNodeRequest& request) = 0;

    /**
     * @brief Transfer replicas of a collection from a resource group to another.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    TransferReplica(const TransferReplicaRequest& request) = 0;

    /**
     * @brief List all the resource groups under the current database.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListResourceGroups(const ListResourceGroupsRequest& request, ListResourceGroupsResponse& response) = 0;

    /**
     * @brief Describe a resource group.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeResourceGroup(const DescribeResourceGroupRequest& request, DescribeResourceGroupResponse& response) = 0;

    /**
     * @brief Create an user with username and password to login milvus.
     * Read the doc for more info: https://milvus.io/docs/users_and_roles.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateUser(const CreateUserRequest& request) = 0;

    /**
     * @brief Update password of an user.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    UpdatePassword(const UpdatePasswordRequest& request) = 0;

    /**
     * @brief Update the description of an existing user.
     *
     * @param [in] request update user request parameters.
     * @return Status operation result.
     */
    virtual Status
    UpdateUser(const UpdateUserRequest& request) = 0;

    /**
     * @brief Drop an user.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropUser(const DropUserRequest& request) = 0;

    /**
     * @brief Describe an user.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeUser(const DescribeUserRequest& request, DescribeUserResponse& response) = 0;

    /**
     * @brief List users.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListUsers(const ListUsersRequest& request, ListUsersResponse& response) = 0;

    /**
     * @brief Create a role with specific privileges.
     * Read the doc for more info: https://milvus.io/docs/users_and_roles.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateRole(const CreateRoleRequest& request) = 0;

    /**
     * @brief Alter an existing role.
     *
     * @param [in] request alter role request parameters.
     * @return Status operation result.
     */
    virtual Status
    AlterRole(const AlterRoleRequest& request) = 0;

    /**
     * @brief Drop a role.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropRole(const DropRoleRequest& request) = 0;

    /**
     * @brief Describe an role.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    DescribeRole(const DescribeRoleRequest& request, DescribeRoleResponse& response) = 0;

    /**
     * @brief List roles.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListRoles(const ListRolesRequest& request, ListRolesResponse& response) = 0;

    /**
     * @brief Grant a role to an user.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    GrantRole(const GrantRoleRequest& request) = 0;

    /**
     * @brief Revoke a role from an user.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RevokeRole(const RevokeRoleRequest& request) = 0;

    /**
     * @brief Grant a privilege to a role on an arbitrary object.
     * The object is identified by its type and name, e.g. a "Collection" named "my_collection",
     * a "Database" named "my_db", or the "Global" scope. Read the doc for more info:
     * https://milvus.io/docs/users_and_roles.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    GrantPrivilege(const GrantPrivilegeRequest& request) = 0;

    /**
     * @brief Revoke a privilege from a role on an arbitrary object.
     * The object is identified by its type and name, e.g. a "Collection" named "my_collection",
     * a "Database" named "my_db", or the "Global" scope. Read the doc for more info:
     * https://milvus.io/docs/users_and_roles.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RevokePrivilege(const RevokePrivilegeRequest& request) = 0;

    /**
     * @brief Grant a privilege or a privilege group to a role.
     * This is V2 proto interface, the V1 interface is no longer used.
     * Read the doc for more info: https://milvus.io/docs/v2.5.x/grant_privileges.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    GrantPrivilegeV2(const GrantPrivilegeV2Request& request) = 0;

    /**
     * @brief Revoke a privilege or a privilege group from a role.
     * This is V2 proto interface, the V1 interface is no longer used.
     * Read the doc for more info: https://milvus.io/docs/v2.5.x/grant_privileges.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RevokePrivilegeV2(const RevokePrivilegeV2Request& request) = 0;

    /**
     * @brief Create a privilege group.
     * Read the doc for more info: https://milvus.io/docs/privilege_group.md
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreatePrivilegeGroup(const CreatePrivilegeGroupRequest& request) = 0;

    /**
     * @brief Drop a privilege group.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropPrivilegeGroup(const DropPrivilegeGroupRequest& request) = 0;

    /**
     * @brief List all the privilege groups.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListPrivilegeGroups(const ListPrivilegeGroupsRequest& request, ListPrivilegeGroupsResponse& response) = 0;

    /**
     * @brief Add privileges to a privilege group.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    AddPrivilegesToGroup(const AddPrivilegesToGroupRequest& request) = 0;

    /**
     * @brief Remove privileges from a privilege group.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    RemovePrivilegesFromGroup(const RemovePrivilegesFromGroupRequest& request) = 0;

    /**
     * @brief Create a row policy for a collection. Creating an existing policy name is an error.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    CreateRowPolicy(const CreateRowPolicyRequest& request) = 0;

    /**
     * @brief Replace the named row policy definition, preserving its server-side identity.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    UpdateRowPolicy(const UpdateRowPolicyRequest& request) = 0;

    /**
     * @brief Drop a row policy by name. Dropping a missing policy succeeds.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DropRowPolicy(const DropRowPolicyRequest& request) = 0;

    /**
     * @brief List the row policies of a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListRowPolicies(const ListRowPoliciesRequest& request, ListRowPoliciesResponse& response) = 0;

    /**
     * @brief Incrementally upsert a non-empty mapping of principal tags for one collection.
     * Keys omitted from this call retain their values.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    SetRLSPrincipalTags(const SetRLSPrincipalTagsRequest& request) = 0;

    /**
     * @brief Get the stored tags of one principal for a collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    GetRLSPrincipalTags(const GetRLSPrincipalTagsRequest& request, GetRLSPrincipalTagsResponse& response) = 0;

    /**
     * @brief List principal names that have stored tags in the collection.
     *
     * @param [in] request input parameters
     * @param [out] response output results
     * @return Status operation successfully or not
     */
    virtual Status
    ListRLSPrincipals(const ListRLSPrincipalsRequest& request, ListRLSPrincipalsResponse& response) = 0;

    /**
     * @brief Delete selected tag keys of a principal, or all tags when no tag key is given.
     *
     * @param [in] request input parameters
     * @return Status operation successfully or not
     */
    virtual Status
    DeleteRLSPrincipalTags(const DeleteRLSPrincipalTagsRequest& request) = 0;

    /**
     * @brief Create a cluster-scoped session exposing DQL interfaces only.
     * @zillizCloudOnly
     *
     * @param [in] cluster_id target cluster identifier
     * @param [out] session cluster-scoped client view
     * @return Status operation successfully or not
     */
    virtual Status
    Session(const std::string& cluster_id, MilvusClientV2SessionPtr& session) = 0;

    /**
     * @brief Get the telemetry manager for diagnostics and custom command handlers.
     * @return the telemetry manager.
     */
    virtual ClientTelemetryManagerPtr
    GetTelemetry() const {
        return nullptr;
    }
};

using MilvusClientV2Ptr = std::shared_ptr<MilvusClientV2>;

}  // namespace milvus
