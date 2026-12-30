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

#include "MilvusConnection.h"

#include <grpc/compression.h>

#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "MilvusInterceptor.h"
#include "grpcpp/security/credentials.h"
#include "utils/Constants.h"
#include "utils/Uri.h"

using grpc::Channel;
using grpc::ClientContext;
using grpc::ClientReader;
using grpc::ClientReaderWriter;
using grpc::ClientWriter;
using grpc::Status;
using Stub = milvus::proto::milvus::MilvusService::Stub;

namespace {

std::shared_ptr<grpc::ChannelCredentials>
createTlsCredentials(const std::string& cert, const std::string& key, const std::string& ca_cert) {
    auto read_contents = [](const std::string& filename) -> std::string {
        if (filename.empty()) {
            return "";
        }
        std::ifstream fs;
        fs.open(filename);
        if (fs) {
            fs.seekg(0, std::ios::end);
            auto size = fs.tellg();
            std::string buffer(size, '\0');
            fs.seekg(0);
            fs.read(&buffer[0], size);
            return std::move(buffer);
        }
        return "";
    };
    grpc::SslCredentialsOptions opt{read_contents(ca_cert), read_contents(key), read_contents(cert)};
    return ::grpc::SslCredentials(opt);
}
}  // namespace

namespace milvus {
MilvusConnection::~MilvusConnection() {
    Disconnect();
}

Status
MilvusConnection::StatusByProtoResponse(const proto::common::Status& status) {
    auto legacy_code = status.error_code();  // compile warning at this line since proto deprecates this method
    if (status.code() != 0 || legacy_code != proto::common::ErrorCode::Success) {
        return Status{StatusCode::SERVER_FAILED, status.reason(), 0, status.code(), legacy_code};
    }
    return Status::OK();
}

Status
MilvusConnection::StatusByProtoResponse(const proto::milvus::GetReplicateInfoResponse& response) {
    (void)response;
    return Status::OK();
}

Status
MilvusConnection::StatusByProtoResponse(const proto::milvus::AlterCollectionSchemaResponse& response) {
    return StatusByProtoResponse(response.alter_status());
}

template <typename Response>
Status
MilvusConnection::StatusByProtoResponse(const Response& response) {
    const proto::common::Status& status = response.status();
    return StatusByProtoResponse(status);
}

Status
MilvusConnection::StatusCodeFromGrpcStatus(const ::grpc::Status& grpc_status) {
    if (grpc_status.ok()) {
        return Status::OK();
    }

    StatusCode code = (grpc_status.error_code() == ::grpc::StatusCode::DEADLINE_EXCEEDED) ? StatusCode::TIMEOUT
                                                                                          : StatusCode::RPC_FAILED;
    return Status{code, grpc_status.error_message(), grpc_status.error_code(), 0, 0};
}

Status
MilvusConnection::Connect(const ConnectParam& param, const std::string& runtime_telemetry_client_id,
                          ClientTelemetryManagerPtr reusable_telemetry, const std::string& telemetry_logical_endpoint) {
    std::shared_ptr<grpc::Channel> channel;
    std::string telemetry_endpoint;
    try {
        // ParseURI() might throw exceptions when the uri/port is invalid
        std::shared_ptr<grpc::ChannelCredentials> credentials{nullptr};
        auto uri = ParseURI(param.Uri());
        telemetry_endpoint = uri.host + ":" + std::to_string(uri.port);

        ::grpc::ChannelArguments args;
        if (param.Compression() == GrpcCompression::GZIP) {
            args.SetCompressionAlgorithm(GRPC_COMPRESS_GZIP);
        }
        args.SetMaxSendMessageSize(-1);     // max send message size: 2GB
        args.SetMaxReceiveMessageSize(-1);  // max receive message size: 2GB
        args.SetInt(GRPC_ARG_KEEPALIVE_TIME_MS, param.KeepaliveTimeMs());
        args.SetInt(GRPC_ARG_KEEPALIVE_TIMEOUT_MS, param.KeepaliveTimeoutMs());
        args.SetInt(GRPC_ARG_KEEPALIVE_PERMIT_WITHOUT_CALLS, param.KeepaliveWithoutCalls() ? 1 : 0);

        if (param.TlsEnabled() || uri.scheme == "https") {
            if (!param.ServerName().empty()) {
                args.SetSslTargetNameOverride(param.ServerName());
            }
            credentials = createTlsCredentials(param.Cert(), param.Key(), param.CaCert());
        } else {
            credentials = ::grpc::InsecureChannelCredentials();
        }

        std::unordered_map<std::string, std::string> metadata;
        metadata["authorization"] = param.Authorizations();

        // param.DbName() might throw exceptions because it internally calls ParseURI()
        auto db_name = param.DbName();
        if (!db_name.empty()) {
            metadata["dbname"] = db_name;
        }

        channel = CreateChannelWithHeaderInterceptor(telemetry_endpoint, credentials, args, metadata);
    } catch (const std::exception& ex) {
        std::string reason = "Exception caught when creating grpc channel: ";
        reason += ex.what();
        return {StatusCode::NOT_CONNECTED, reason};
    }

    auto connected =
        channel->WaitForConnected(std::chrono::system_clock::now() + std::chrono::milliseconds{param.ConnectTimeout()});
    if (!connected) {
        std::string reason = "Failed to create grpc channel to the uri: " + param.Uri();
        return {StatusCode::NOT_CONNECTED, reason};
    }

    std::shared_ptr<Stub> stub;
    ClientTelemetryManagerPtr telemetry;
    std::string reported_endpoint;
    std::string connection_scope;
    try {
        auto stub_holder = proto::milvus::MilvusService::NewStub(channel);
        stub = std::shared_ptr<Stub>(std::move(stub_holder));
        auto reusable_client_id =
            runtime_telemetry_client_id.empty() ? telemetry_client_id_ : runtime_telemetry_client_id;
        reported_endpoint = telemetry_logical_endpoint.empty() ? telemetry_endpoint : telemetry_logical_endpoint;
        connection_scope = reported_endpoint + "#" + std::to_string(std::hash<std::string>{}(param.Authorizations()));
        const bool can_reuse_telemetry =
            reusable_telemetry != nullptr && reusable_telemetry->MatchesConnection(param.Telemetry(), connection_scope);
        telemetry = can_reuse_telemetry
                        ? std::move(reusable_telemetry)
                        : std::make_shared<ClientTelemetryManager>(param.Telemetry(), reusable_client_id);
    } catch (const std::exception& exception) {
        return {StatusCode::UNKNOWN_ERROR,
                std::string("Failed to prepare client telemetry transport: ") + exception.what()};
    } catch (...) {
        return {StatusCode::UNKNOWN_ERROR, "Failed to prepare client telemetry transport"};
    }

    // grpc channel has been create, now we call the proto::milvus::MilvusClient::Connect() interface
    // to send some basic information of client to the server, including the sdk type, version, etc.
    try {
        proto::milvus::ConnectRequest rpc_request;
        auto client_info = rpc_request.mutable_client_info();
        client_info->set_sdk_type("CPP");
        client_info->set_user(param.Username());
        client_info->set_sdk_version(GetBuildVersion());
        client_info->set_host(param.Host());

        auto now = std::chrono::system_clock::now();
        std::time_t now_time = std::chrono::system_clock::to_time_t(now);
        std::tm* local_time = std::localtime(&now_time);
        std::stringstream ss;
        ss << std::put_time(local_time, "%Y-%m-%d %H:%M:%S");
        client_info->set_local_time(ss.str());

        // the default value of ConnectTimeout is 10 seconds, means if the server could not return response
        // in 10 seconds, the MilvusClient will return an error
        ::grpc::ClientContext context;
        if (param.ConnectTimeout() > 0) {
            auto deadline = now + std::chrono::milliseconds{param.ConnectTimeout()};
            context.set_deadline(deadline);
        }

        proto::milvus::ConnectResponse rpc_response;
        auto grpc_status = stub->Connect(&context, rpc_request, &rpc_response);
        auto status = StatusCodeFromGrpcStatus(grpc_status);
        if (!status.IsOk()) {
            return status;
        }

        status = StatusByProtoResponse(rpc_response);
        if (!status.IsOk()) {
            return status;
        }

        telemetry->AttachChannel(channel, param.Username(), param.DbName(), reported_endpoint, GetBuildVersion(),
                                 connection_scope);
        {
            std::lock_guard<std::mutex> lock(stub_mtx_);
            param_ = param;
            channel_ = std::move(channel);
            stub_ = std::move(stub);
            telemetry_ = telemetry;
            telemetry_client_id_ = telemetry->ClientId();
            telemetry_logical_endpoint_ = telemetry_logical_endpoint;
        }
        telemetry->Start();
        return Status::OK();
    } catch (const std::exception& e) {
        return StatusFromException(e);
    } catch (...) {
        return StatusFromUnknownException();
    }
}

ConnectParam&
MilvusConnection::GetConnectParam() {
    return param_;
}

ClientTelemetryManagerPtr
MilvusConnection::GetTelemetry() const {
    std::lock_guard<std::mutex> lock(stub_mtx_);
    return telemetry_;
}

Status
MilvusConnection::Disconnect(bool stop_telemetry) {
    ClientTelemetryManagerPtr telemetry;
    {
        std::lock_guard<std::mutex> lock(stub_mtx_);
        telemetry = telemetry_;
    }
    if (stop_telemetry && telemetry != nullptr) {
        telemetry->Stop();
    }
    std::lock_guard<std::mutex> lock(stub_mtx_);
    stub_.reset();
    channel_.reset();
    telemetry_.reset();
    return Status::OK();
}

Status
MilvusConnection::UseDatabase(const std::string& db_name) {
    ConnectParam candidate_param;
    ClientTelemetryManagerPtr telemetry;
    std::string telemetry_client_id;
    std::string telemetry_logical_endpoint;
    {
        std::lock_guard<std::mutex> lock(stub_mtx_);
        candidate_param = param_;
        telemetry = telemetry_;
        telemetry_client_id = telemetry_client_id_;
        telemetry_logical_endpoint = telemetry_logical_endpoint_;
    }
    candidate_param.SetDbName(db_name);

    // Connect builds and validates a private channel/stub, and only replaces this connection's
    // published transport after the handshake and telemetry handoff both succeed. On failure the
    // existing database, channel, stub, and telemetry manager remain fully usable.
    return Connect(candidate_param, telemetry_client_id, std::move(telemetry), telemetry_logical_endpoint);
}

Status
MilvusConnection::ResetUserCredentials(const std::string& username, const std::string& password) {
    ConnectParam candidate_param;
    ClientTelemetryManagerPtr telemetry;
    std::string telemetry_client_id;
    std::string telemetry_logical_endpoint;
    {
        std::lock_guard<std::mutex> lock(stub_mtx_);
        candidate_param = param_;
        telemetry = telemetry_;
        telemetry_client_id = telemetry_client_id_;
        telemetry_logical_endpoint = telemetry_logical_endpoint_;
    }
    candidate_param.SetAuthorizations(username, password);

    // Connect builds and validates a private channel/stub, and only replaces this connection's
    // published transport after the handshake and telemetry handoff both succeed. On failure the
    // existing credentials, channel, stub, and telemetry manager remain fully usable.
    return Connect(candidate_param, telemetry_client_id, std::move(telemetry), telemetry_logical_endpoint);
}

Status
MilvusConnection::CheckHealth(const proto::milvus::CheckHealthRequest& request,
                              proto::milvus::CheckHealthResponse& response, const GrpcContextOptions& options) {
    return grpcCall("CheckHealth", &Stub::CheckHealth, request, response, options);
}

Status
MilvusConnection::ConnectRpc(const proto::milvus::ConnectRequest& request, proto::milvus::ConnectResponse& response,
                             const GrpcContextOptions& options) {
    return grpcCall("Connect", &Stub::Connect, request, response, options);
}

Status
MilvusConnection::CreateDatabase(const proto::milvus::CreateDatabaseRequest& request, proto::common::Status& response,
                                 const GrpcContextOptions& options) {
    return grpcCall("CreateDatabase", &Stub::CreateDatabase, request, response, options);
}

Status
MilvusConnection::DropDatabase(const proto::milvus::DropDatabaseRequest& request, proto::common::Status& response,
                               const GrpcContextOptions& options) {
    return grpcCall("DropDatabase", &Stub::DropDatabase, request, response, options);
}

Status
MilvusConnection::ListDatabases(const proto::milvus::ListDatabasesRequest& request,
                                proto::milvus::ListDatabasesResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ListDatabases", &Stub::ListDatabases, request, response, options);
}

Status
MilvusConnection::AlterDatabase(const proto::milvus::AlterDatabaseRequest& request, proto::common::Status& response,
                                const GrpcContextOptions& options) {
    return grpcCall("AlterDatabase", &Stub::AlterDatabase, request, response, options);
}

Status
MilvusConnection::DescribeDatabase(const proto::milvus::DescribeDatabaseRequest& request,
                                   proto::milvus::DescribeDatabaseResponse& response,
                                   const GrpcContextOptions& options) {
    return grpcCall("DescribeDatabase", &Stub::DescribeDatabase, request, response, options);
}

Status
MilvusConnection::GetVersion(const proto::milvus::GetVersionRequest& request,
                             proto::milvus::GetVersionResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetVersion", &Stub::GetVersion, request, response, options);
}

Status
MilvusConnection::CreateCollection(const proto::milvus::CreateCollectionRequest& request,
                                   proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("CreateCollection", &Stub::CreateCollection, request, response, options);
}

Status
MilvusConnection::DropCollection(const proto::milvus::DropCollectionRequest& request, proto::common::Status& response,
                                 const GrpcContextOptions& options) {
    return grpcCall("DropCollection", &Stub::DropCollection, request, response, options);
}

Status
MilvusConnection::TruncateCollection(const proto::milvus::TruncateCollectionRequest& request,
                                     proto::milvus::TruncateCollectionResponse& response,
                                     const GrpcContextOptions& options) {
    return grpcCall("TruncateCollection", &Stub::TruncateCollection, request, response, options);
}

Status
MilvusConnection::HasCollection(const proto::milvus::HasCollectionRequest& request,
                                proto::milvus::BoolResponse& response, const GrpcContextOptions& options) {
    return grpcCall("HasCollection", &Stub::HasCollection, request, response, options);
}

Status
MilvusConnection::LoadCollection(const proto::milvus::LoadCollectionRequest& request, proto::common::Status& response,
                                 const GrpcContextOptions& options) {
    return grpcCall("LoadCollection", &Stub::LoadCollection, request, response, options);
}

Status
MilvusConnection::ReleaseCollection(const proto::milvus::ReleaseCollectionRequest& request,
                                    proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("ReleaseCollection", &Stub::ReleaseCollection, request, response, options);
}

Status
MilvusConnection::DescribeCollection(const proto::milvus::DescribeCollectionRequest& request,
                                     proto::milvus::DescribeCollectionResponse& response,
                                     const GrpcContextOptions& options) {
    return grpcCall("DescribeCollection", &Stub::DescribeCollection, request, response, options);
}

Status
MilvusConnection::BatchDescribeCollection(const proto::milvus::BatchDescribeCollectionRequest& request,
                                          proto::milvus::BatchDescribeCollectionResponse& response,
                                          const GrpcContextOptions& options) {
    return grpcCall("BatchDescribeCollection", &Stub::BatchDescribeCollection, request, response, options);
}

Status
MilvusConnection::GetReplicas(const proto::milvus::GetReplicasRequest& request,
                              proto::milvus::GetReplicasResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetReplicas", &Stub::GetReplicas, request, response, options);
}

Status
MilvusConnection::RenameCollection(const proto::milvus::RenameCollectionRequest& request,
                                   proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("RenameCollection", &Stub::RenameCollection, request, response, options);
}

Status
MilvusConnection::GetCollectionStatistics(const proto::milvus::GetCollectionStatisticsRequest& request,
                                          proto::milvus::GetCollectionStatisticsResponse& response,
                                          const GrpcContextOptions& options) {
    return grpcCall("GetCollectionStatistics", &Stub::GetCollectionStatistics, request, response, options);
}

Status
MilvusConnection::ShowCollections(const proto::milvus::ShowCollectionsRequest& request,
                                  proto::milvus::ShowCollectionsResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ShowCollections", &Stub::ShowCollections, request, response, options);
}

Status
MilvusConnection::GetLoadState(const proto::milvus::GetLoadStateRequest& request,
                               proto::milvus::GetLoadStateResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetLoadState", &Stub::GetLoadState, request, response, options);
}

Status
MilvusConnection::GetLoadingProgress(const proto::milvus::GetLoadingProgressRequest request,
                                     proto::milvus::GetLoadingProgressResponse& response,
                                     const GrpcContextOptions& options) {
    return grpcCall("GetLoadingProgress", &Stub::GetLoadingProgress, request, response, options);
}

Status
MilvusConnection::AlterCollection(const proto::milvus::AlterCollectionRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("AlterCollection", &Stub::AlterCollection, request, response, options);
}

Status
MilvusConnection::AlterCollectionField(const proto::milvus::AlterCollectionFieldRequest& request,
                                       proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("AlterCollectionField", &Stub::AlterCollectionField, request, response, options);
}

Status
MilvusConnection::AlterCollectionSchema(const proto::milvus::AlterCollectionSchemaRequest& request,
                                        proto::milvus::AlterCollectionSchemaResponse& response,
                                        const GrpcContextOptions& options) {
    return grpcCall("AlterCollectionSchema", &Stub::AlterCollectionSchema, request, response, options);
}

Status
MilvusConnection::AddCollectionField(const proto::milvus::AddCollectionFieldRequest& request,
                                     proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("AddCollectionField", &Stub::AddCollectionField, request, response, options);
}

Status
MilvusConnection::AddCollectionStructField(const proto::milvus::AddCollectionStructFieldRequest& request,
                                           proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("AddCollectionStructField", &Stub::AddCollectionStructField, request, response, options);
}

Status
MilvusConnection::AddCollectionFunction(const proto::milvus::AddCollectionFunctionRequest& request,
                                        proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("AddCollectionFunction", &Stub::AddCollectionFunction, request, response, options);
}

Status
MilvusConnection::AlterCollectionFunction(const proto::milvus::AlterCollectionFunctionRequest& request,
                                          proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("AlterCollectionFunction", &Stub::AlterCollectionFunction, request, response, options);
}

Status
MilvusConnection::DropCollectionFunction(const proto::milvus::DropCollectionFunctionRequest& request,
                                         proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("DropCollectionFunction", &Stub::DropCollectionFunction, request, response, options);
}

Status
MilvusConnection::CreatePartition(const proto::milvus::CreatePartitionRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("CreatePartition", &Stub::CreatePartition, request, response, options);
}

Status
MilvusConnection::DropPartition(const proto::milvus::DropPartitionRequest& request, proto::common::Status& response,
                                const GrpcContextOptions& options) {
    return grpcCall("DropPartition", &Stub::DropPartition, request, response, options);
}

Status
MilvusConnection::HasPartition(const proto::milvus::HasPartitionRequest& request, proto::milvus::BoolResponse& response,
                               const GrpcContextOptions& options) {
    return grpcCall("HasPartition", &Stub::HasPartition, request, response, options);
}

Status
MilvusConnection::ShowPartitions(const proto::milvus::ShowPartitionsRequest& request,
                                 proto::milvus::ShowPartitionsResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ShowPartitions", &Stub::ShowPartitions, request, response, options);
}

Status
MilvusConnection::LoadPartitions(const proto::milvus::LoadPartitionsRequest& request, proto::common::Status& response,
                                 const GrpcContextOptions& options) {
    return grpcCall("LoadPartitions", &Stub::LoadPartitions, request, response, options);
}

Status
MilvusConnection::ReleasePartitions(const proto::milvus::ReleasePartitionsRequest& request,
                                    proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("ReleasePartitions", &Stub::ReleasePartitions, request, response, options);
}

Status
MilvusConnection::GetPartitionStatistics(const proto::milvus::GetPartitionStatisticsRequest& request,
                                         proto::milvus::GetPartitionStatisticsResponse& response,
                                         const GrpcContextOptions& options) {
    return grpcCall("GetPartitionStatistics", &Stub::GetPartitionStatistics, request, response, options);
}

Status
MilvusConnection::CreateAlias(const proto::milvus::CreateAliasRequest& request, proto::common::Status& response,
                              const GrpcContextOptions& options) {
    return grpcCall("CreateAlias", &Stub::CreateAlias, request, response, options);
}

Status
MilvusConnection::DropAlias(const proto::milvus::DropAliasRequest& request, proto::common::Status& response,
                            const GrpcContextOptions& options) {
    return grpcCall("DropAlias", &Stub::DropAlias, request, response, options);
}

Status
MilvusConnection::AlterAlias(const proto::milvus::AlterAliasRequest& request, proto::common::Status& response,
                             const GrpcContextOptions& options) {
    return grpcCall("AlterAlias", &Stub::AlterAlias, request, response, options);
}

Status
MilvusConnection::DescribeAlias(const proto::milvus::DescribeAliasRequest& request,
                                proto::milvus::DescribeAliasResponse& response, const GrpcContextOptions& options) {
    return grpcCall("DescribeAlias", &Stub::DescribeAlias, request, response, options);
}

Status
MilvusConnection::ListAliases(const proto::milvus::ListAliasesRequest& request,
                              proto::milvus::ListAliasesResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ListAliases", &Stub::ListAliases, request, response, options);
}

Status
MilvusConnection::CreateIndex(const proto::milvus::CreateIndexRequest& request, proto::common::Status& response,
                              const GrpcContextOptions& options) {
    return grpcCall("CreateIndex", &Stub::CreateIndex, request, response, options);
}

Status
MilvusConnection::DescribeIndex(const proto::milvus::DescribeIndexRequest& request,
                                proto::milvus::DescribeIndexResponse& response, const GrpcContextOptions& options) {
    return grpcCall("DescribeIndex", &Stub::DescribeIndex, request, response, options);
}

Status
MilvusConnection::GetIndexState(const proto::milvus::GetIndexStateRequest& request,
                                proto::milvus::GetIndexStateResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetIndexState", &Stub::GetIndexState, request, response, options);
}

Status
MilvusConnection::GetIndexBuildProgress(const proto::milvus::GetIndexBuildProgressRequest& request,
                                        proto::milvus::GetIndexBuildProgressResponse& response,
                                        const GrpcContextOptions& options) {
    return grpcCall("GetIndexBuildProgress", &Stub::GetIndexBuildProgress, request, response, options);
}

Status
MilvusConnection::DropIndex(const proto::milvus::DropIndexRequest& request, proto::common::Status& response,
                            const GrpcContextOptions& options) {
    return grpcCall("DropIndex", &Stub::DropIndex, request, response, options);
}

Status
MilvusConnection::AlterIndex(const proto::milvus::AlterIndexRequest& request, proto::common::Status& response,
                             const GrpcContextOptions& options) {
    return grpcCall("AlterIndex", &Stub::AlterIndex, request, response, options);
}

Status
MilvusConnection::Flush(const proto::milvus::FlushRequest& request, proto::milvus::FlushResponse& response,
                        const GrpcContextOptions& options) {
    return grpcCall("Flush", &Stub::Flush, request, response, options);
}

Status
MilvusConnection::Insert(const proto::milvus::InsertRequest& request, proto::milvus::MutationResult& response,
                         const GrpcContextOptions& options) {
    return grpcCall("Insert", &Stub::Insert, request, response, options);
}

Status
MilvusConnection::Upsert(const proto::milvus::UpsertRequest& request, proto::milvus::MutationResult& response,
                         const GrpcContextOptions& options) {
    return grpcCall("Upsert", &Stub::Upsert, request, response, options);
}

Status
MilvusConnection::Delete(const proto::milvus::DeleteRequest& request, proto::milvus::MutationResult& response,
                         const GrpcContextOptions& options) {
    return grpcCall("Delete", &Stub::Delete, request, response, options);
}

Status
MilvusConnection::Search(const proto::milvus::SearchRequest& request, proto::milvus::SearchResults& response,
                         const GrpcContextOptions& options) {
    return grpcCall("Search", &Stub::Search, request, response, options);
}

Status
MilvusConnection::HybridSearch(const proto::milvus::HybridSearchRequest& request,
                               proto::milvus::SearchResults& response, const GrpcContextOptions& options) {
    return grpcCall("HybridSearch", &Stub::HybridSearch, request, response, options);
}

Status
MilvusConnection::Query(const proto::milvus::QueryRequest& request, proto::milvus::QueryResults& response,
                        const GrpcContextOptions& options) {
    return grpcCall("Query", &Stub::Query, request, response, options);
}

Status
MilvusConnection::ExecuteDQL(const proto::milvus::ExecuteDQLRequest& request,
                             proto::milvus::ExecuteDQLResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ExecuteDQL", &Stub::ExecuteDQL, request, response, options);
}

Status
MilvusConnection::RunAnalyzer(const proto::milvus::RunAnalyzerRequest& request,
                              proto::milvus::RunAnalyzerResponse& response, const GrpcContextOptions& options) {
    return grpcCall("RunAnalyzer", &Stub::RunAnalyzer, request, response, options);
}

Status
MilvusConnection::GetFlushState(const proto::milvus::GetFlushStateRequest& request,
                                proto::milvus::GetFlushStateResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetFlushState", &Stub::GetFlushState, request, response, options);
}

Status
MilvusConnection::FlushAll(const proto::milvus::FlushAllRequest& request, proto::milvus::FlushAllResponse& response,
                           const GrpcContextOptions& options) {
    return grpcCall("FlushAll", &Stub::FlushAll, request, response, options);
}

Status
MilvusConnection::GetFlushAllState(const proto::milvus::GetFlushAllStateRequest& request,
                                   proto::milvus::GetFlushAllStateResponse& response,
                                   const GrpcContextOptions& options) {
    return grpcCall("GetFlushAllState", &Stub::GetFlushAllState, request, response, options);
}

Status
MilvusConnection::RefreshExternalCollection(const proto::milvus::RefreshExternalCollectionRequest& request,
                                            proto::milvus::RefreshExternalCollectionResponse& response,
                                            const GrpcContextOptions& options) {
    return grpcCall("RefreshExternalCollection", &Stub::RefreshExternalCollection, request, response, options);
}

Status
MilvusConnection::GetRefreshExternalCollectionProgress(
    const proto::milvus::GetRefreshExternalCollectionProgressRequest& request,
    proto::milvus::GetRefreshExternalCollectionProgressResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetRefreshExternalCollectionProgress", &Stub::GetRefreshExternalCollectionProgress, request,
                    response, options);
}

Status
MilvusConnection::ListRefreshExternalCollectionJobs(
    const proto::milvus::ListRefreshExternalCollectionJobsRequest& request,
    proto::milvus::ListRefreshExternalCollectionJobsResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ListRefreshExternalCollectionJobs", &Stub::ListRefreshExternalCollectionJobs, request, response,
                    options);
}

Status
MilvusConnection::AddFileResource(const proto::milvus::AddFileResourceRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("AddFileResource", &Stub::AddFileResource, request, response, options);
}

Status
MilvusConnection::RemoveFileResource(const proto::milvus::RemoveFileResourceRequest& request,
                                     proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("RemoveFileResource", &Stub::RemoveFileResource, request, response, options);
}

Status
MilvusConnection::ListFileResources(const proto::milvus::ListFileResourcesRequest& request,
                                    proto::milvus::ListFileResourcesResponse& response,
                                    const GrpcContextOptions& options) {
    return grpcCall("ListFileResources", &Stub::ListFileResources, request, response, options);
}

Status
MilvusConnection::GetPersistentSegmentInfo(const proto::milvus::GetPersistentSegmentInfoRequest& request,
                                           proto::milvus::GetPersistentSegmentInfoResponse& response,
                                           const GrpcContextOptions& options) {
    return grpcCall("GetPersistentSegmentInfo", &Stub::GetPersistentSegmentInfo, request, response, options);
}

Status
MilvusConnection::GetQuerySegmentInfo(const proto::milvus::GetQuerySegmentInfoRequest& request,
                                      proto::milvus::GetQuerySegmentInfoResponse& response,
                                      const GrpcContextOptions& options) {
    return grpcCall("GetQuerySegmentInfo", &Stub::GetQuerySegmentInfo, request, response, options);
}

Status
MilvusConnection::GetMetrics(const proto::milvus::GetMetricsRequest& request,
                             proto::milvus::GetMetricsResponse& response, const GrpcContextOptions& options) {
    return grpcCall("GetMetrics", &Stub::GetMetrics, request, response, options);
}

Status
MilvusConnection::LoadBalance(const proto::milvus::LoadBalanceRequest& request, proto::common::Status& response,
                              const GrpcContextOptions& options) {
    return grpcCall("LoadBalance", &Stub::LoadBalance, request, response, options);
}

Status
MilvusConnection::GetCompactionState(const proto::milvus::GetCompactionStateRequest& request,
                                     proto::milvus::GetCompactionStateResponse& response,
                                     const GrpcContextOptions& options) {
    return grpcCall("GetCompactionState", &Stub::GetCompactionState, request, response, options);
}

Status
MilvusConnection::ManualCompaction(const proto::milvus::ManualCompactionRequest& request,
                                   proto::milvus::ManualCompactionResponse& response,
                                   const GrpcContextOptions& options) {
    return grpcCall("ManualCompaction", &Stub::ManualCompaction, request, response, options);
}

Status
MilvusConnection::GetCompactionPlans(const proto::milvus::GetCompactionPlansRequest& request,
                                     proto::milvus::GetCompactionPlansResponse& response,
                                     const GrpcContextOptions& options) {
    return grpcCall("GetCompactionPlans", &Stub::GetCompactionStateWithPlans, request, response, options);
}

Status
MilvusConnection::ListRunningRequests(const proto::milvus::ListRunningRequestsRequest& request,
                                      proto::milvus::ListRunningRequestsResponse& response,
                                      const GrpcContextOptions& options) {
    return grpcCall("ListRunningRequests", &Stub::ListRunningRequests, request, response, options);
}

Status
MilvusConnection::CancelRequests(const proto::milvus::CancelRequestsRequest& request,
                                 proto::milvus::CancelRequestsResponse& response, const GrpcContextOptions& options) {
    return grpcCall("CancelRequests", &Stub::CancelRequests, request, response, options);
}

Status
MilvusConnection::CreateSnapshot(const proto::milvus::CreateSnapshotRequest& request, proto::common::Status& response,
                                 const GrpcContextOptions& options) {
    return grpcCall("CreateSnapshot", &Stub::CreateSnapshot, request, response, options);
}

Status
MilvusConnection::DropSnapshot(const proto::milvus::DropSnapshotRequest& request, proto::common::Status& response,
                               const GrpcContextOptions& options) {
    return grpcCall("DropSnapshot", &Stub::DropSnapshot, request, response, options);
}

Status
MilvusConnection::ListSnapshots(const proto::milvus::ListSnapshotsRequest& request,
                                proto::milvus::ListSnapshotsResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ListSnapshots", &Stub::ListSnapshots, request, response, options);
}

Status
MilvusConnection::DescribeSnapshot(const proto::milvus::DescribeSnapshotRequest& request,
                                   proto::milvus::DescribeSnapshotResponse& response,
                                   const GrpcContextOptions& options) {
    return grpcCall("DescribeSnapshot", &Stub::DescribeSnapshot, request, response, options);
}

Status
MilvusConnection::RestoreSnapshot(const proto::milvus::RestoreSnapshotRequest& request,
                                  proto::milvus::RestoreSnapshotResponse& response, const GrpcContextOptions& options) {
    return grpcCall("RestoreSnapshot", &Stub::RestoreSnapshot, request, response, options);
}

Status
MilvusConnection::GetRestoreSnapshotState(const proto::milvus::GetRestoreSnapshotStateRequest& request,
                                          proto::milvus::GetRestoreSnapshotStateResponse& response,
                                          const GrpcContextOptions& options) {
    return grpcCall("GetRestoreSnapshotState", &Stub::GetRestoreSnapshotState, request, response, options);
}

Status
MilvusConnection::ListRestoreSnapshotJobs(const proto::milvus::ListRestoreSnapshotJobsRequest& request,
                                          proto::milvus::ListRestoreSnapshotJobsResponse& response,
                                          const GrpcContextOptions& options) {
    return grpcCall("ListRestoreSnapshotJobs", &Stub::ListRestoreSnapshotJobs, request, response, options);
}

Status
MilvusConnection::PinSnapshotData(const proto::milvus::PinSnapshotDataRequest& request,
                                  proto::milvus::PinSnapshotDataResponse& response, const GrpcContextOptions& options) {
    return grpcCall("PinSnapshotData", &Stub::PinSnapshotData, request, response, options);
}

Status
MilvusConnection::UnpinSnapshotData(const proto::milvus::UnpinSnapshotDataRequest& request,
                                    proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("UnpinSnapshotData", &Stub::UnpinSnapshotData, request, response, options);
}

Status
MilvusConnection::CreateCredential(const proto::milvus::CreateCredentialRequest& request,
                                   proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("CreateCredential", &Stub::CreateCredential, request, response, options);
}

Status
MilvusConnection::UpdateCredential(const proto::milvus::UpdateCredentialRequest& request,
                                   proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("UpdateCredential", &Stub::UpdateCredential, request, response, options);
}

Status
MilvusConnection::DeleteCredential(const proto::milvus::DeleteCredentialRequest& request,
                                   proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("DeleteCredential", &Stub::DeleteCredential, request, response, options);
}

Status
MilvusConnection::ListCredUsers(const proto::milvus::ListCredUsersRequest& request,
                                proto::milvus::ListCredUsersResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ListCredUsers", &Stub::ListCredUsers, request, response, options);
}

Status
MilvusConnection::CreateResourceGroup(const proto::milvus::CreateResourceGroupRequest& request,
                                      proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("CreateResourceGroup", &Stub::CreateResourceGroup, request, response, options);
}

Status
MilvusConnection::DropResourceGroup(const proto::milvus::DropResourceGroupRequest& request,
                                    proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("DropResourceGroup", &Stub::DropResourceGroup, request, response, options);
}
Status
MilvusConnection::UpdateResourceGroups(const proto::milvus::UpdateResourceGroupsRequest& request,
                                       proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("UpdateResourceGroups", &Stub::UpdateResourceGroups, request, response, options);
}

Status
MilvusConnection::TransferNode(const proto::milvus::TransferNodeRequest& request, proto::common::Status& response,
                               const GrpcContextOptions& options) {
    return grpcCall("TransferNode", &Stub::TransferNode, request, response, options);
}

Status
MilvusConnection::TransferReplica(const proto::milvus::TransferReplicaRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("TransferReplica", &Stub::TransferReplica, request, response, options);
}

Status
MilvusConnection::ListResourceGroups(const proto::milvus::ListResourceGroupsRequest& request,
                                     proto::milvus::ListResourceGroupsResponse& response,
                                     const GrpcContextOptions& options) {
    return grpcCall("ListResourceGroups", &Stub::ListResourceGroups, request, response, options);
}

Status
MilvusConnection::DescribeResourceGroup(const proto::milvus::DescribeResourceGroupRequest& request,
                                        proto::milvus::DescribeResourceGroupResponse& response,
                                        const GrpcContextOptions& options) {
    return grpcCall("DescribeResourceGroup", &Stub::DescribeResourceGroup, request, response, options);
}

Status
MilvusConnection::GetReplicateConfiguration(const proto::milvus::GetReplicateConfigurationRequest& request,
                                            proto::milvus::GetReplicateConfigurationResponse& response,
                                            const GrpcContextOptions& options) {
    return grpcCall("GetReplicateConfiguration", &Stub::GetReplicateConfiguration, request, response, options);
}

Status
MilvusConnection::UpdateReplicateConfiguration(const proto::milvus::UpdateReplicateConfigurationRequest& request,
                                               proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("UpdateReplicateConfiguration", &Stub::UpdateReplicateConfiguration, request, response, options);
}

Status
MilvusConnection::GetReplicateInfo(const proto::milvus::GetReplicateInfoRequest& request,
                                   proto::milvus::GetReplicateInfoResponse& response,
                                   const GrpcContextOptions& options) {
    return grpcCall("GetReplicateInfo", &Stub::GetReplicateInfo, request, response, options);
}

Status
MilvusConnection::DumpMessages(const proto::milvus::DumpMessagesRequest& request, const GrpcContextOptions& options,
                               const std::function<Status(const proto::common::ImmutableMessage&)>& on_message) {
    try {
        std::shared_ptr<proto::milvus::MilvusService::Stub> stub;
        {
            std::lock_guard<std::mutex> lock(stub_mtx_);
            stub = stub_;
        }
        if (stub == nullptr) {
            return {StatusCode::NOT_CONNECTED, "Connection is not ready!"};
        }

        ::grpc::ClientContext context;
        if (options.timeout > 0) {
            auto deadline = std::chrono::system_clock::now() + std::chrono::milliseconds{options.timeout};
            context.set_deadline(deadline);
        }

        auto reader = stub->DumpMessages(&context, request);
        proto::milvus::DumpMessagesResponse response;
        while (reader->Read(&response)) {
            switch (response.response_case()) {
                case proto::milvus::DumpMessagesResponse::kStatus: {
                    auto status = StatusByProtoResponse(response.status());
                    if (!status.IsOk()) {
                        return status;
                    }
                    break;
                }
                case proto::milvus::DumpMessagesResponse::kMessage: {
                    auto status = on_message(response.message());
                    if (!status.IsOk()) {
                        return status;
                    }
                    break;
                }
                case proto::milvus::DumpMessagesResponse::RESPONSE_NOT_SET:
                default:
                    return {StatusCode::SERVER_FAILED, "Unexpected empty dumpMessages response"};
            }
        }

        auto grpc_status = reader->Finish();
        if (!grpc_status.ok()) {
            return StatusCodeFromGrpcStatus(grpc_status);
        }
        return Status::OK();
    } catch (const std::exception& e) {
        return StatusFromException(e);
    } catch (...) {
        return StatusFromUnknownException();
    }
}

Status
MilvusConnection::SelectUser(const proto::milvus::SelectUserRequest& request,
                             proto::milvus::SelectUserResponse& response, const GrpcContextOptions& options) {
    return grpcCall("SelectUser", &Stub::SelectUser, request, response, options);
}

Status
MilvusConnection::SelectRole(const proto::milvus::SelectRoleRequest& request,
                             proto::milvus::SelectRoleResponse& response, const GrpcContextOptions& options) {
    return grpcCall("SelectRole", &Stub::SelectRole, request, response, options);
}

Status
MilvusConnection::SelectGrant(const proto::milvus::SelectGrantRequest& request,
                              proto::milvus::SelectGrantResponse& response, const GrpcContextOptions& options) {
    return grpcCall("SelectGrant", &Stub::SelectGrant, request, response, options);
}

Status
MilvusConnection::CreateRole(const proto::milvus::CreateRoleRequest& request, proto::common::Status& response,
                             const GrpcContextOptions& options) {
    return grpcCall("CreateRole", &Stub::CreateRole, request, response, options);
}

Status
MilvusConnection::AlterRole(const proto::milvus::AlterRoleRequest& request, proto::common::Status& response,
                            const GrpcContextOptions& options) {
    return grpcCall("AlterRole", &Stub::AlterRole, request, response, options);
}

Status
MilvusConnection::DropRole(const proto::milvus::DropRoleRequest& request, proto::common::Status& response,
                           const GrpcContextOptions& options) {
    return grpcCall("DropRole", &Stub::DropRole, request, response, options);
}

Status
MilvusConnection::OperateUserRole(const proto::milvus::OperateUserRoleRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("OperateUserRole", &Stub::OperateUserRole, request, response, options);
}

Status
MilvusConnection::OperatePrivilege(const proto::milvus::OperatePrivilegeRequest& request,
                                   proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("OperatePrivilege", &Stub::OperatePrivilege, request, response, options);
}

Status
MilvusConnection::OperatePrivilegeV2(const proto::milvus::OperatePrivilegeV2Request& request,
                                     proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("OperatePrivilegeV2", &Stub::OperatePrivilegeV2, request, response, options);
}

Status
MilvusConnection::CreatePrivilegeGroup(const proto::milvus::CreatePrivilegeGroupRequest& request,
                                       proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("CreatePrivilegeGroup", &Stub::CreatePrivilegeGroup, request, response, options);
}

Status
MilvusConnection::DropPrivilegeGroup(const proto::milvus::DropPrivilegeGroupRequest& request,
                                     proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("DropPrivilegeGroup", &Stub::DropPrivilegeGroup, request, response, options);
}

Status
MilvusConnection::ListPrivilegeGroups(const proto::milvus::ListPrivilegeGroupsRequest& request,
                                      proto::milvus::ListPrivilegeGroupsResponse& response,
                                      const GrpcContextOptions& options) {
    return grpcCall("ListPrivilegeGroups", &Stub::ListPrivilegeGroups, request, response, options);
}

Status
MilvusConnection::OperatePrivilegeGroup(const proto::milvus::OperatePrivilegeGroupRequest& request,
                                        proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("OperatePrivilegeGroup", &Stub::OperatePrivilegeGroup, request, response, options);
}

Status
MilvusConnection::CreateRowPolicy(const proto::milvus::CreateRowPolicyRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("CreateRowPolicy", &Stub::CreateRowPolicy, request, response, options);
}

Status
MilvusConnection::UpdateRowPolicy(const proto::milvus::UpdateRowPolicyRequest& request, proto::common::Status& response,
                                  const GrpcContextOptions& options) {
    return grpcCall("UpdateRowPolicy", &Stub::UpdateRowPolicy, request, response, options);
}

Status
MilvusConnection::DropRowPolicy(const proto::milvus::DropRowPolicyRequest& request, proto::common::Status& response,
                                const GrpcContextOptions& options) {
    return grpcCall("DropRowPolicy", &Stub::DropRowPolicy, request, response, options);
}

Status
MilvusConnection::ListRowPolicies(const proto::milvus::ListRowPoliciesRequest& request,
                                  proto::milvus::ListRowPoliciesResponse& response, const GrpcContextOptions& options) {
    return grpcCall("ListRowPolicies", &Stub::ListRowPolicies, request, response, options);
}

Status
MilvusConnection::SetRLSPrincipalTags(const proto::milvus::SetRLSPrincipalTagsRequest& request,
                                      proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("SetRLSPrincipalTags", &Stub::SetRLSPrincipalTags, request, response, options);
}

Status
MilvusConnection::GetRLSPrincipalTags(const proto::milvus::GetRLSPrincipalTagsRequest& request,
                                      proto::milvus::GetRLSPrincipalTagsResponse& response,
                                      const GrpcContextOptions& options) {
    return grpcCall("GetRLSPrincipalTags", &Stub::GetRLSPrincipalTags, request, response, options);
}

Status
MilvusConnection::ListRLSPrincipals(const proto::milvus::ListRLSPrincipalsRequest& request,
                                    proto::milvus::ListRLSPrincipalsResponse& response,
                                    const GrpcContextOptions& options) {
    return grpcCall("ListRLSPrincipals", &Stub::ListRLSPrincipals, request, response, options);
}

Status
MilvusConnection::DeleteRLSPrincipalTags(const proto::milvus::DeleteRLSPrincipalTagsRequest& request,
                                         proto::common::Status& response, const GrpcContextOptions& options) {
    return grpcCall("DeleteRLSPrincipalTags", &Stub::DeleteRLSPrincipalTags, request, response, options);
}

}  // namespace milvus
