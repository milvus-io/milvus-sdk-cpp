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

#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "../mocks/MilvusMockedTest.h"
#include "../mocks/Utils.h"
#include "milvus/MilvusClientV2.h"
#include "utils/TypeUtils.h"

using ::testing::_;
using ::testing::Property;

namespace {

milvus::MilvusClientV2Ptr
CreateConnectedClient(testing::StrictMock<milvus::MilvusMockedService>& service, uint16_t port) {
    EXPECT_CALL(service, Connect(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::ConnectRequest*,
                     milvus::proto::milvus::ConnectResponse*) { return ::grpc::Status{}; });

    auto client = milvus::MilvusClientV2::Create();
    auto status = client->Connect(milvus::ConnectParam{"127.0.0.1", port});
    EXPECT_TRUE(status.IsOk());
    return client;
}

int
CountParam(const google::protobuf::RepeatedPtrField<milvus::proto::common::KeyValuePair>& params,
           const std::string& key, const std::string& value) {
    int count = 0;
    for (const auto& param : params) {
        if (param.key() == key) {
            ++count;
            EXPECT_EQ(param.value(), value);
        }
    }
    return count;
}

void
FillSearchResults(milvus::proto::milvus::SearchResults* response) {
    response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
    auto* results = response->mutable_results();
    results->set_num_queries(1);
    results->set_primary_field_name("id");
    results->mutable_topks()->Add(0);
}

}  // namespace

TEST_F(UnconnectMilvusMockedTest, V2SessionValidationAndClose) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    milvus::MilvusClientV2SessionPtr session;
    ASSERT_TRUE(client->Session("existing", session).IsOk());
    auto status = client->Session("", session);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(session, nullptr);

    status = client->Session("cluster-a", session);
    ASSERT_TRUE(status.IsOk());
    ASSERT_NE(session, nullptr);
    EXPECT_EQ(session->ClusterID(), "cluster-a");

    std::weak_ptr<milvus::MilvusClientV2> weak_client = client;
    session->Close();
    session->Close();
    client.reset();
    EXPECT_TRUE(weak_client.expired());

    milvus::QueryRequest request;
    milvus::QueryResponse response;
    status = session->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::NOT_CONNECTED);
    EXPECT_EQ(status.Message(), "MilvusClient session is closed");
}

TEST_F(UnconnectMilvusMockedTest, V2IteratorsRejectOrderByBeforeRpc) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    EXPECT_CALL(service_, DescribeCollection(_, _, _)).Times(0);
    EXPECT_CALL(service_, Query(_, _, _)).Times(0);
    EXPECT_CALL(service_, Search(_, _, _)).Times(0);

    milvus::QueryIteratorRequest query_request;
    query_request.WithCollectionName("foo").AddOrderByField(milvus::OrderByField("price"));
    milvus::QueryIteratorPtr query_iterator;
    auto status = client->QueryIterator(query_request, query_iterator);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "ORDER BY with iterator is not supported");

    milvus::SearchIteratorRequest search_request;
    search_request.WithCollectionName("foo").AddOrderByField(milvus::OrderByField("price"));
    milvus::SearchIteratorPtr search_iterator;
    status = client->SearchIterator(search_request, search_iterator);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "ORDER BY with iterator is not supported");
}

TEST_F(UnconnectMilvusMockedTest, V2SearchIteratorRejectsIDs) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    milvus::SearchIteratorRequest request;
    static_cast<milvus::SearchRequest&>(request).WithIDs(std::vector<int64_t>{1});
    milvus::SearchIteratorPtr iterator;

    auto status = client->SearchIterator(request, iterator);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Search iterator does not support IDs as search targets");
    EXPECT_EQ(iterator, nullptr);
}

TEST_F(UnconnectMilvusMockedTest, V2QueryIteratorRejectsIDs) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    EXPECT_CALL(service_, DescribeCollection(_, _, _)).Times(0);
    EXPECT_CALL(service_, Query(_, _, _)).Times(0);

    milvus::QueryIteratorRequest request;
    static_cast<milvus::QueryRequest&>(request).WithIDs(std::vector<int64_t>{1});
    milvus::QueryIteratorPtr iterator;

    auto status = client->QueryIterator(request, iterator);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Query iterator does not support IDs");
    EXPECT_EQ(iterator, nullptr);
}

TEST_F(UnconnectMilvusMockedTest, V2SessionUnaryRoutingAndIsolation) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());
    milvus::MilvusClientV2SessionPtr session_a;
    milvus::MilvusClientV2SessionPtr session_b;
    ASSERT_TRUE(client->Session("cluster-a", session_a).IsOk());
    ASSERT_TRUE(client->Session("cluster-b", session_b).IsOk());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::SearchRequest* request,
                     milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(CountParam(request->search_params(), "cluster_id", "cluster-a"), 1);
            FillSearchResults(response);
            return ::grpc::Status{};
        });
    milvus::SearchRequest search_request;
    search_request.WithCollectionName("foo").WithLimit(1).AddFloatVector({0.1f, 0.2f});
    milvus::SearchResponse search_response;
    EXPECT_TRUE(session_a->Search(search_request, search_response).IsOk());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* request,
                     milvus::proto::milvus::QueryResults*) {
            EXPECT_EQ(CountParam(request->query_params(), "cluster_id", "cluster-b"), 1);
            return ::grpc::Status{};
        });
    milvus::QueryRequest query_request;
    query_request.WithCollectionName("foo");
    milvus::QueryResponse query_response;
    EXPECT_TRUE(session_b->Query(query_request, query_response).IsOk());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* request,
                     milvus::proto::milvus::QueryResults*) {
            EXPECT_EQ(CountParam(request->query_params(), "cluster_id", "cluster-b"), 1);
            return ::grpc::Status{};
        });
    milvus::GrepRequest grep_request;
    grep_request.WithCollectionName("foo").WithTextField("body").WithArgs("-i -e 'milvus'");
    milvus::QueryResponse grep_response;
    EXPECT_TRUE(session_b->Grep(grep_request, grep_response).IsOk());

    EXPECT_CALL(service_, HybridSearch(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::HybridSearchRequest* request,
                     milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(CountParam(request->rank_params(), "cluster_id", "cluster-a"), 1);
            for (const auto& sub_request : request->requests()) {
                EXPECT_EQ(CountParam(sub_request.search_params(), "cluster_id", "cluster-a"), 0);
            }
            FillSearchResults(response);
            return ::grpc::Status{};
        });
    auto sub_request = std::make_shared<milvus::SubSearchRequest>();
    sub_request->WithLimit(1).AddFloatVector({0.1f, 0.2f});
    milvus::HybridSearchRequest hybrid_request;
    hybrid_request.WithCollectionName("foo")
        .AddSubRequest(sub_request)
        .WithLimit(1)
        .WithRerank(std::make_shared<milvus::RRFRerank>(60));
    milvus::HybridSearchResponse hybrid_response;
    EXPECT_TRUE(session_a->HybridSearch(hybrid_request, hybrid_response).IsOk());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* request,
                     milvus::proto::milvus::QueryResults*) {
            EXPECT_EQ(CountParam(request->query_params(), "cluster_id", "cluster-a"), 0);
            return ::grpc::Status{};
        });
    EXPECT_TRUE(client->Query(query_request, query_response).IsOk());
}

TEST_F(UnconnectMilvusMockedTest, V2SessionExecuteDqlRoutesWithClusterId) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());
    milvus::MilvusClientV2SessionPtr session_a;
    ASSERT_TRUE(client->Session("cluster-a", session_a).IsOk());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::ExecuteDQLRequest* request,
                     milvus::proto::milvus::ExecuteDQLResponse* response) {
            if (request->requests_size() != 1) {
                ADD_FAILURE() << "Expected one request, got " << request->requests_size();
                return ::grpc::Status{};
            }
            EXPECT_EQ(CountParam(request->requests(0).search().search_params(), "cluster_id", "cluster-a"), 1);
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* result = response->add_results();
            result->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillSearchResults(result->mutable_search());
            return ::grpc::Status{};
        });

    milvus::SearchRequest search_request;
    search_request.WithCollectionName("foo").WithLimit(1).AddFloatVector({0.1f, 0.2f});
    milvus::ExecuteDqlRequest request;
    request.AddRequest(search_request);
    milvus::ExecuteDqlResponse response;
    EXPECT_TRUE(session_a->ExecuteDql(request, response).IsOk());
    ASSERT_EQ(response.Results().size(), 1u);
    EXPECT_TRUE(response.Results()[0].Ok());
}

TEST_F(UnconnectMilvusMockedTest, V2QueryByIDsAndRejectsFilterCombination) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    const std::string collection_name = "query_by_ids";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    EXPECT_CALL(
        service_,
        DescribeCollection(
            _, Property(&milvus::proto::milvus::DescribeCollectionRequest::collection_name, collection_name), _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                      milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });
    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* request,
                     milvus::proto::milvus::QueryResults*) {
            EXPECT_EQ(request->expr(), "id in {pks_to_query}");
            const auto& templates = request->expr_template_values();
            const auto ids = templates.find("pks_to_query");
            EXPECT_NE(ids, templates.end());
            if (ids == templates.end()) {
                return ::grpc::Status{};
            }
            EXPECT_TRUE(ids->second.has_array_val());
            const auto& values = ids->second.array_val().long_data().data();
            EXPECT_EQ(values.size(), 3);
            EXPECT_EQ(values.Get(0), 1);
            EXPECT_EQ(values.Get(1), 2);
            EXPECT_EQ(values.Get(2), 3);
            return ::grpc::Status{};
        });

    milvus::QueryRequest request;
    request.WithCollectionName(collection_name).WithIDs({1, 2, 3});
    milvus::QueryResponse response;
    EXPECT_TRUE(client->Query(request, response).IsOk());
    EXPECT_TRUE(request.Filter().empty());

    const std::string string_collection_name = "query_by_string_ids";
    milvus::CollectionSchema string_schema(string_collection_name);
    string_schema.AddField(milvus::FieldSchema("key", milvus::DataType::VARCHAR, "", true, false).WithMaxLength(64));
    EXPECT_CALL(
        service_,
        DescribeCollection(
            _, Property(&milvus::proto::milvus::DescribeCollectionRequest::collection_name, string_collection_name), _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                      milvus::proto::milvus::DescribeCollectionResponse* describe_response) {
            describe_response->set_collectionid(101);
            milvus::ConvertCollectionSchema(string_schema, *describe_response->mutable_schema());
            return ::grpc::Status{};
        });
    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* query_request,
                     milvus::proto::milvus::QueryResults*) {
            EXPECT_EQ(query_request->expr(), "key in {pks_to_query}");
            const auto& templates = query_request->expr_template_values();
            const auto ids = templates.find("pks_to_query");
            EXPECT_NE(ids, templates.end());
            if (ids == templates.end()) {
                return ::grpc::Status{};
            }
            const auto& values = ids->second.array_val().string_data().data();
            EXPECT_EQ(values.size(), 2);
            EXPECT_EQ(values.Get(0), "a");
            EXPECT_EQ(values.Get(1), "b");
            return ::grpc::Status{};
        });

    milvus::QueryRequest string_request;
    string_request.WithCollectionName(string_collection_name).WithIDs(std::vector<std::string>{"a", "b"});
    EXPECT_TRUE(client->Query(string_request, response).IsOk());

    EXPECT_CALL(service_, DescribeCollection(_, _, _)).Times(0);
    EXPECT_CALL(service_, Query(_, _, _)).Times(0);
    request.WithFilter("id > 0");
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Filter and IDs cannot be set at the same time");
}

TEST_F(UnconnectMilvusMockedTest, V2QuerySurfacesCostExtraInfo) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest*,
                     milvus::proto::milvus::QueryResults* response) {
            auto* extra_info = response->mutable_status()->mutable_extra_info();
            (*extra_info)["report_value"] = "101";
            (*extra_info)["scanned_remote_bytes"] = "102";
            (*extra_info)["scanned_total_bytes"] = "103";
            (*extra_info)["cache_hit_ratio"] = "0.5";
            return ::grpc::Status{};
        });

    milvus::QueryRequest request;
    request.WithCollectionName("cost_collection").WithFilter("id > 0");
    milvus::QueryResponse response;
    EXPECT_TRUE(client->Query(request, response).IsOk());

    EXPECT_EQ(response.Cost(), 101);
    EXPECT_EQ(response.ScannedRemoteBytes(), 102);
    EXPECT_EQ(response.ScannedTotalBytes(), 103);
    EXPECT_FLOAT_EQ(response.CacheHitRatio(), 0.5f);
}

TEST_F(UnconnectMilvusMockedTest, V2SessionIteratorsRouteEveryRequestWithoutMutatingInput) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());
    milvus::MilvusClientV2SessionPtr session;
    ASSERT_TRUE(client->Session("cluster-a", session).IsOk());

    const std::string collection_name = "foo";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    schema.AddField(milvus::FieldSchema("vec", milvus::DataType::FLOAT_VECTOR).WithDimension(2));

    EXPECT_CALL(service_, DescribeCollection(_, _, _))
        .Times(2)
        .WillRepeatedly([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                            milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });

    EXPECT_CALL(service_, Query(_, _, _))
        .Times(2)
        .WillRepeatedly([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* request,
                           milvus::proto::milvus::QueryResults* response) {
            EXPECT_EQ(CountParam(request->query_params(), "cluster_id", "cluster-a"), 1);
            response->set_session_ts(123);
            return ::grpc::Status{};
        });

    milvus::QueryIteratorRequest query_request;
    query_request.WithCollectionName(collection_name).WithLimit(1);
    milvus::QueryIteratorPtr query_iterator;
    EXPECT_TRUE(session->QueryIterator(query_request, query_iterator).IsOk());
    EXPECT_EQ(query_request.CollectionID(), 0);
    milvus::QueryResults query_results;
    EXPECT_TRUE(query_iterator->Next(query_results).IsOk());

    int search_calls = 0;
    EXPECT_CALL(service_, Search(_, _, _))
        .Times(2)
        .WillRepeatedly([&](::grpc::ServerContext*, const milvus::proto::milvus::SearchRequest* request,
                            milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(CountParam(request->search_params(), "cluster_id", "cluster-a"), 1);
            ++search_calls;
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* results = response->mutable_results();
            results->set_num_queries(1);
            results->set_primary_field_name("id");
            results->mutable_search_iterator_v2_results()->set_token("token");
            if (search_calls == 1) {
                results->mutable_topks()->Add(0);
            } else {
                results->mutable_topks()->Add(1);
                results->mutable_ids()->mutable_int_id()->add_data(1);
                results->mutable_scores()->Add(0.1f);
            }
            return ::grpc::Status{};
        });

    milvus::SearchIteratorRequest search_request;
    search_request.WithCollectionName(collection_name).WithAnnsField("vec").WithMetricType(milvus::MetricType::COSINE);
    search_request.WithLimit(1).AddFloatVector({0.1f, 0.2f});
    milvus::SearchIteratorPtr search_iterator;
    EXPECT_TRUE(session->SearchIterator(search_request, search_iterator).IsOk());
    EXPECT_EQ(search_request.CollectionID(), 0);
    milvus::SingleResult search_results;
    EXPECT_TRUE(search_iterator->Next(search_results).IsOk());
}

TEST_F(UnconnectMilvusMockedTest, V2SessionSearchIteratorV1FallbackRoutesRequests) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());
    milvus::MilvusClientV2SessionPtr session;
    ASSERT_TRUE(client->Session("cluster-a", session).IsOk());

    const std::string collection_name = "foo";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    schema.AddField(milvus::FieldSchema("vec", milvus::DataType::FLOAT_VECTOR).WithDimension(2));
    EXPECT_CALL(service_, DescribeCollection(_, _, _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                      milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });

    int call_count = 0;
    EXPECT_CALL(service_, Search(_, _, _))
        .Times(2)
        .WillRepeatedly([&](::grpc::ServerContext*, const milvus::proto::milvus::SearchRequest* request,
                            milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(CountParam(request->search_params(), "cluster_id", "cluster-a"), 1);
            ++call_count;
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* results = response->mutable_results();
            results->set_num_queries(1);
            results->set_primary_field_name("id");
            if (call_count == 1) {
                results->mutable_topks()->Add(0);
            } else {
                results->mutable_topks()->Add(1);
                results->mutable_ids()->mutable_int_id()->add_data(1);
                results->mutable_scores()->Add(0.1f);
            }
            return ::grpc::Status{};
        });

    milvus::SearchIteratorRequest request;
    request.WithCollectionName(collection_name).WithAnnsField("vec").WithMetricType(milvus::MetricType::COSINE);
    request.WithLimit(1).AddFloatVector({0.1f, 0.2f});
    milvus::SearchIteratorPtr iterator;
    EXPECT_TRUE(session->SearchIterator(request, iterator).IsOk());
    EXPECT_EQ(request.CollectionID(), 0);
}

TEST_F(UnconnectMilvusMockedTest, V2SearchIteratorProbeFailurePreservesServerCode) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    const std::string collection_name = "foo";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    schema.AddField(milvus::FieldSchema("vec", milvus::DataType::FLOAT_VECTOR).WithDimension(2));
    EXPECT_CALL(service_, DescribeCollection(_, _, _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                      milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });

    // the compatibility probe Search fails with a server-side business error
    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::SearchRequest*,
                      milvus::proto::milvus::SearchResults* response) {
            response->mutable_status()->set_code(1100);
            response->mutable_status()->set_reason(
                "collection foo has no vector field, search is not supported: invalid parameter");
            return ::grpc::Status{};
        });

    milvus::SearchIteratorRequest request;
    request.WithCollectionName(collection_name).WithAnnsField("vec").WithMetricType(milvus::MetricType::L2);
    request.SetBatchSize(1);
    request.WithLimit(2).AddFloatVector({1.f, 0.f});
    milvus::SearchIteratorPtr iterator;
    auto status = client->SearchIterator(request, iterator);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.ServerCode(), 1100);
    EXPECT_NE(status.Message().find("Fail to init search iterator, error: "), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, V2SearchIteratorV1FallbackWrapPreservesServerCode) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    const std::string collection_name = "foo";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    schema.AddField(milvus::FieldSchema("vec", milvus::DataType::FLOAT_VECTOR).WithDimension(2));
    EXPECT_CALL(service_, DescribeCollection(_, _, _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                      milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });

    int call_count = 0;
    EXPECT_CALL(service_, Search(_, _, _))
        .Times(2)
        .WillRepeatedly([&](::grpc::ServerContext*, const milvus::proto::milvus::SearchRequest*,
                            milvus::proto::milvus::SearchResults* response) {
            ++call_count;
            if (call_count == 1) {
                // the V2 compatibility probe succeeds with an empty token, forcing the V1 fallback
                response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
                response->mutable_results()->mutable_search_iterator_v2_results()->set_token("");
                return ::grpc::Status{};
            }
            // the V1 init Search fails with a server-side business error
            response->mutable_status()->set_code(1100);
            response->mutable_status()->set_reason(
                "collection foo has no vector field, search is not supported: invalid parameter");
            return ::grpc::Status{};
        });

    milvus::SearchIteratorRequest request;
    request.WithCollectionName(collection_name).WithAnnsField("vec").WithMetricType(milvus::MetricType::L2);
    request.SetBatchSize(1);
    request.WithLimit(2).AddFloatVector({1.f, 0.f});
    milvus::SearchIteratorPtr iterator;
    auto status = client->SearchIterator(request, iterator);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.ServerCode(), 1100);
    EXPECT_NE(status.Message().find("Unable to create search iterator, error: "), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, V2SessionGetRoutesTranslatedQuery) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());
    milvus::MilvusClientV2SessionPtr session;
    ASSERT_TRUE(client->Session("cluster-a", session).IsOk());

    const std::string collection_name = "foo";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    EXPECT_CALL(
        service_,
        DescribeCollection(
            _, Property(&milvus::proto::milvus::DescribeCollectionRequest::collection_name, collection_name), _))
        .WillOnce([&](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                      milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });
    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::QueryRequest* request,
                     milvus::proto::milvus::QueryResults*) {
            EXPECT_EQ(CountParam(request->query_params(), "cluster_id", "cluster-a"), 1);
            return ::grpc::Status{};
        });

    milvus::GetRequest request;
    request.WithCollectionName(collection_name).WithIDs(std::vector<int64_t>{1});
    milvus::GetResponse response;
    EXPECT_TRUE(session->Get(request, response).IsOk());
}

TEST_F(UnconnectMilvusMockedTest, SetRetryParamAfterConnect) {
    auto client = CreateConnectedClient(service_, server_.ListenPort());

    milvus::RetryParam retry_param;
    retry_param.SetMaxRetryTimes(3);
    retry_param.SetInitialBackOffMs(100);
    retry_param.SetMaxBackOffMs(1000);

    auto status = client->SetRetryParam(retry_param);
    EXPECT_TRUE(status.IsOk());
}
