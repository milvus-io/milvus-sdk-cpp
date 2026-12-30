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
#include <utility>

#include "../mocks/MilvusMockedTest.h"
#include "milvus/MilvusClientV2.h"
#include "utils/TypeUtils.h"

using ::milvus::StatusCode;
using ::testing::_;
using ::testing::Property;

namespace {

std::shared_ptr<milvus::MilvusClientV2>
CreateConnectedV2Client(testing::StrictMock<::milvus::MilvusMockedService>& service, uint16_t port) {
    EXPECT_CALL(service, Connect(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ConnectRequest*,
                     ::milvus::proto::milvus::ConnectResponse*) { return ::grpc::Status{}; });

    auto client = milvus::MilvusClientV2::Create();
    milvus::ConnectParam connect_param{"127.0.0.1", port};
    auto status = client->Connect(connect_param);
    EXPECT_TRUE(status.IsOk());
    return client;
}

milvus::HybridSearchRequest
CreateV2HybridSearchRequest() {
    auto sub_request = std::make_shared<milvus::SubSearchRequest>();
    sub_request->WithAnnsField("anns_dummy").WithLimit(1);
    sub_request->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});

    milvus::HybridSearchRequest request;
    request.WithCollectionName("foo");
    request.AddSubRequest(sub_request);
    request.WithLimit(1);
    request.WithRerank(std::make_shared<milvus::RRFRerank>(60));
    return request;
}

milvus::SearchRequest
CreateV2SearchRequest() {
    milvus::SearchRequest request;
    request.WithCollectionName("foo");
    request.WithAnnsField("anns_dummy");
    request.WithFilter("id > 0");
    request.WithLimit(1);
    request.AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    return request;
}

void
FillMinimalV2SearchResults(::milvus::proto::milvus::SearchResults* response) {
    response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
    response->set_session_ts(123456);
    auto* results = response->mutable_results();
    results->set_num_queries(1);
    results->set_top_k(1);
    results->set_primary_field_name("id");
    results->mutable_topks()->Add(1);
    results->mutable_scores()->Add(0.1f);
    results->mutable_ids()->mutable_int_id()->add_data(10000);
}

}  // namespace

TEST_F(UnconnectMilvusMockedTest, SearchResponseExtraInfoMetadata) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest*,
                     ::milvus::proto::milvus::SearchResults* response) {
            FillMinimalV2SearchResults(response);
            auto* extra_info = response->mutable_status()->mutable_extra_info();
            (*extra_info)["report_value"] = "101";
            (*extra_info)["scanned_remote_bytes"] = "102";
            (*extra_info)["scanned_total_bytes"] = "103";
            (*extra_info)["cache_hit_ratio"] = "0.5";
            return ::grpc::Status{};
        });

    auto request = CreateV2SearchRequest();
    milvus::SearchResponse response;
    auto status = client->Search(request, response);

    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(response.SessionTs(), 123456u);
    EXPECT_EQ(response.Cost(), 101);
    EXPECT_EQ(response.ScannedRemoteBytes(), 102);
    EXPECT_EQ(response.ScannedTotalBytes(), 103);
    EXPECT_FLOAT_EQ(response.CacheHitRatio(), 0.5f);
    EXPECT_EQ(response.Results().Results().size(), 1);
}

TEST_F(UnconnectMilvusMockedTest, SearchResponseExtraInfoMalformedFallback) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest*,
                     ::milvus::proto::milvus::SearchResults* response) {
            FillMinimalV2SearchResults(response);
            auto* extra_info = response->mutable_status()->mutable_extra_info();
            (*extra_info)["report_value"] = "abc";
            (*extra_info)["scanned_remote_bytes"] = "102";
            (*extra_info)["scanned_total_bytes"] = "bad-total";
            (*extra_info)["cache_hit_ratio"] = "bad-ratio";
            return ::grpc::Status{};
        });

    auto request = CreateV2SearchRequest();
    milvus::SearchResponse response;
    auto status = client->Search(request, response);

    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(response.SessionTs(), 123456u);
    EXPECT_EQ(response.Cost(), -1);
    EXPECT_EQ(response.ScannedRemoteBytes(), 102);
    EXPECT_EQ(response.ScannedTotalBytes(), -1);
    EXPECT_FLOAT_EQ(response.CacheHitRatio(), -1.0f);
    EXPECT_EQ(response.Results().Results().size(), 1);
}

TEST_F(UnconnectMilvusMockedTest, SearchAggregation) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest* request,
                     ::milvus::proto::milvus::SearchResults* response) {
            EXPECT_TRUE(request->has_search_aggregation());
            const auto& aggregation = request->search_aggregation();
            EXPECT_EQ(aggregation.fields_size(), 2);
            EXPECT_EQ(aggregation.fields(0), "category");
            EXPECT_EQ(aggregation.size(), 5);
            EXPECT_EQ(aggregation.metrics().at("doc_count").op(), "count");
            EXPECT_EQ(aggregation.order(0).key(), "doc_count");
            EXPECT_EQ(aggregation.top_hits().sort(0).field_name(), "_score");
            EXPECT_EQ(aggregation.sub_aggregation().fields(0), "brand");

            FillMinimalV2SearchResults(response);
            auto bucket = response->mutable_results()->add_agg_buckets();
            bucket->set_count(7);
            auto key = bucket->add_key();
            key->set_field_id(101);
            key->set_field_name("category");
            key->set_string_val("books");
            (*bucket->mutable_metrics())["doc_count"].set_int_val(7);
            auto hit = bucket->add_hits();
            hit->set_int_pk(10000);
            hit->set_score(0.91f);
            auto title = hit->add_fields();
            title->set_field_id(201);
            title->set_field_name("title");
            title->set_string_val("Book A");
            auto payload = hit->add_fields();
            payload->set_field_id(202);
            payload->set_field_name("payload");
            payload->set_bytes_val(std::string("\x01\x02\x03", 3));
            auto sub_group = bucket->add_sub_groups();
            sub_group->set_count(3);
            auto sub_key = sub_group->add_key();
            sub_key->set_field_name("brand");
            sub_key->set_string_val("acme");
            response->mutable_results()->add_agg_topks(1);
            return ::grpc::Status{};
        });

    auto top_hits = std::make_shared<milvus::AggregationTopHits>(2);
    top_hits->AddSort({"_score", milvus::AggregationDirection::DESC});
    auto sub_aggregation = std::make_shared<milvus::SearchAggregation>(std::vector<std::string>{"brand"}, 3);
    auto aggregation = std::make_shared<milvus::SearchAggregation>(std::vector<std::string>{"category", "region"}, 5);
    aggregation->AddMetric("doc_count", {milvus::AggregationMetricOp::COUNT, "*"})
        .AddOrder({"doc_count", milvus::AggregationDirection::DESC})
        .WithTopHits(top_hits)
        .WithSubAggregation(sub_aggregation);

    auto request = CreateV2SearchRequest();
    request.WithSearchAggregation(aggregation);
    milvus::SearchResponse response;
    auto status = client->Search(request, response);

    ASSERT_TRUE(status.IsOk());
    ASSERT_EQ(response.AggregationBuckets().size(), 1);
    const auto& bucket = response.AggregationBuckets().at(0).at(0);
    EXPECT_EQ(bucket.count, 7);
    EXPECT_EQ(bucket.key.at(0).value.get<std::string>(), "books");
    EXPECT_EQ(bucket.metrics.at("doc_count").get<int64_t>(), 7);
    EXPECT_EQ(bucket.hits.at(0).id.get<int64_t>(), 10000);
    EXPECT_EQ(bucket.hits.at(0).fields.at("title").get<std::string>(), "Book A");
    EXPECT_TRUE(bucket.hits.at(0).fields.at("payload").is_binary());
    EXPECT_EQ(bucket.sub_groups.at(0).key.at(0).value.get<std::string>(), "acme");
}

TEST_F(UnconnectMilvusMockedTest, SearchAggregationConversionFailureLeavesResponseUnchanged) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest*,
                     ::milvus::proto::milvus::SearchResults* response) {
            FillMinimalV2SearchResults(response);
            auto* extra_info = response->mutable_status()->mutable_extra_info();
            (*extra_info)["report_value"] = "101";
            (*extra_info)["scanned_remote_bytes"] = "102";
            (*extra_info)["scanned_total_bytes"] = "103";
            (*extra_info)["cache_hit_ratio"] = "0.5";
            response->mutable_results()->add_agg_buckets()->set_count(7);
            response->mutable_results()->add_agg_topks(1);
            return ::grpc::Status{};
        })
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest*,
                     ::milvus::proto::milvus::SearchResults* response) {
            FillMinimalV2SearchResults(response);
            response->set_session_ts(654321);
            response->mutable_results()->mutable_ids()->mutable_int_id()->set_data(0, 20000);
            auto* extra_info = response->mutable_status()->mutable_extra_info();
            (*extra_info)["report_value"] = "201";
            (*extra_info)["scanned_remote_bytes"] = "202";
            (*extra_info)["scanned_total_bytes"] = "203";
            (*extra_info)["cache_hit_ratio"] = "0.75";
            response->mutable_results()->add_agg_buckets()->set_count(8);
            response->mutable_results()->add_agg_topks(2);
            return ::grpc::Status{};
        });

    auto request = CreateV2SearchRequest();
    milvus::SearchResponse response;
    ASSERT_TRUE(client->Search(request, response).IsOk());
    ASSERT_EQ(response.Results().Results().size(), 1);
    ASSERT_EQ(response.AggregationBuckets().size(), 1);
    ASSERT_EQ(response.AggregationBuckets().at(0).size(), 1);

    auto status = client->Search(request, response);

    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(response.Results().Results().at(0).Ids().IntIDArray(), (std::vector<int64_t>{10000}));
    EXPECT_EQ(response.AggregationBuckets().at(0).at(0).count, 7);
    EXPECT_EQ(response.SessionTs(), 123456u);
    EXPECT_EQ(response.Cost(), 101);
    EXPECT_EQ(response.ScannedRemoteBytes(), 102);
    EXPECT_EQ(response.ScannedTotalBytes(), 103);
    EXPECT_FLOAT_EQ(response.CacheHitRatio(), 0.5f);
}
TEST_F(UnconnectMilvusMockedTest, HybridSearchResponseExtraInfoMetadata) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, HybridSearch(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::HybridSearchRequest*,
                     ::milvus::proto::milvus::SearchResults* response) {
            FillMinimalV2SearchResults(response);
            auto* extra_info = response->mutable_status()->mutable_extra_info();
            (*extra_info)["report_value"] = "201";
            (*extra_info)["scanned_remote_bytes"] = "202";
            (*extra_info)["scanned_total_bytes"] = "203";
            (*extra_info)["cache_hit_ratio"] = "0.25";
            return ::grpc::Status{};
        });

    auto request = CreateV2HybridSearchRequest();
    milvus::HybridSearchResponse response;
    auto status = client->HybridSearch(request, response);

    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(response.SessionTs(), 123456u);
    EXPECT_EQ(response.Cost(), 201);
    EXPECT_EQ(response.ScannedRemoteBytes(), 202);
    EXPECT_EQ(response.ScannedTotalBytes(), 203);
    EXPECT_FLOAT_EQ(response.CacheHitRatio(), 0.25f);
    EXPECT_EQ(response.Results().Results().size(), 1);
}

TEST_F(UnconnectMilvusMockedTest, HybridSearchFunctionChainsOnWire) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    const ::milvus::proto::schema::FunctionChainStage stage =
        ::milvus::proto::schema::FunctionChainStage::FunctionChainStageL2Rerank;
    EXPECT_CALL(service_,
                HybridSearch(_, Property(&::milvus::proto::milvus::HybridSearchRequest::function_chains_size, 1), _))
        .WillOnce([stage](::grpc::ServerContext*, const ::milvus::proto::milvus::HybridSearchRequest* request,
                          ::milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(request->function_chains(0).stage(), stage);
            EXPECT_EQ(request->function_chains(0).ops_size(), 1);
            EXPECT_EQ(request->function_chains(0).ops(0).op(), "limit");
            FillMinimalV2SearchResults(response);
            return ::grpc::Status{};
        });

    auto sub_request = std::make_shared<milvus::SubSearchRequest>();
    sub_request->WithAnnsField("anns_dummy").WithLimit(1);
    sub_request->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(5);

    milvus::HybridSearchRequest request;
    request.WithCollectionName("foo");
    request.AddSubRequest(sub_request);
    request.WithLimit(1);
    request.AddFunctionChain(chain);

    milvus::HybridSearchResponse response;
    auto status = client->HybridSearch(request, response);
    EXPECT_TRUE(status.IsOk());
    EXPECT_EQ(response.Results().Results().size(), 1);
}

TEST_F(UnconnectMilvusMockedTest, SearchRlsContext) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest* request,
                     ::milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(request->rls_principal(), "alice");
            EXPECT_TRUE(request->skip_rls());
            FillMinimalV2SearchResults(response);
            return ::grpc::Status{};
        });

    auto request = CreateV2SearchRequest();
    request.WithRLSPrincipal("alice").WithSkipRLS(true);
    milvus::SearchResponse response;
    auto status = client->Search(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, QueryRlsContext) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::QueryRequest* request,
                     ::milvus::proto::milvus::QueryResults* response) {
            EXPECT_EQ(request->collection_name(), "foo");
            EXPECT_EQ(request->rls_principal(), "bob");
            EXPECT_FALSE(request->skip_rls());
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            return ::grpc::Status{};
        });

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithRLSPrincipal("bob");
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlBatchSendsSearchRequestsAndUnpacksResults) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            if (request->requests_size() != 2) {
                ADD_FAILURE() << "Expected two requests, got " << request->requests_size();
                return ::grpc::Status{};
            }
            EXPECT_EQ(request->requests(0).search().collection_name(), "foo");
            EXPECT_EQ(request->requests(1).search().collection_name(), "bar");
            EXPECT_EQ(request->requests(0).search().db_name(), "");
            EXPECT_EQ(request->requests(1).search().db_name(), "db_x");
            EXPECT_EQ(request->max_concurrency(), 4);
            if (!request->has_timeout_ms()) {
                ADD_FAILURE() << "Expected a timeout budget";
                return ::grpc::Status{};
            }
            EXPECT_EQ(request->timeout_ms(), 3000);
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            for (int i = 0; i < 2; ++i) {
                auto* result = response->add_results();
                result->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
                FillMinimalV2SearchResults(result->mutable_search());
                auto* extra_info = result->mutable_search()->mutable_status()->mutable_extra_info();
                (*extra_info)["report_value"] = "101";
                (*extra_info)["scanned_remote_bytes"] = "102";
                (*extra_info)["scanned_total_bytes"] = "103";
                (*extra_info)["cache_hit_ratio"] = "0.5";
            }
            return ::grpc::Status{};
        });

    milvus::SearchRequest search_foo = CreateV2SearchRequest();
    search_foo.WithCollectionName("foo");
    milvus::SearchRequest search_bar = CreateV2SearchRequest();
    search_bar.WithCollectionName("bar").WithDatabaseName("db_x");

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).WithTimeoutMs(3000).AddRequest(search_foo).AddRequest(search_bar);

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 2);
    for (const auto& item : response.Results()) {
        EXPECT_TRUE(item.Ok());
        EXPECT_TRUE(item.HasSearch());
        EXPECT_EQ(item.Search().Results().size(), 1u);
        EXPECT_EQ(item.SessionTs(), 123456);
        EXPECT_EQ(item.Cost(), 101);
        EXPECT_EQ(item.ScannedRemoteBytes(), 102);
        EXPECT_EQ(item.ScannedTotalBytes(), 103);
        EXPECT_FLOAT_EQ(item.CacheHitRatio(), 0.5f);
    }
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlRejectsEmptyBatch) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::ExecuteDqlRequest request;
    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlIsolatesPerItemFailures) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            // item 0 fails without a search payload
            auto* failed = response->add_results();
            failed->mutable_status()->set_code(1100);
            failed->mutable_status()->set_reason("item-level failure");
            // item 1 succeeds
            auto* ok = response->add_results();
            ok->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(ok->mutable_search());
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest()).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 2);

    EXPECT_FALSE(response.Results()[0].Ok());
    EXPECT_FALSE(response.Results()[0].HasSearch());
    EXPECT_EQ(response.Results()[0].GetStatus().ServerCode(), 1100);

    EXPECT_TRUE(response.Results()[1].Ok());
    EXPECT_TRUE(response.Results()[1].HasSearch());
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlRejectsResultCountMismatch) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest()).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::UNKNOWN_ERROR);
    EXPECT_NE(status.Message().find("result count mismatch"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlIsolatesSuccessWithoutSearchPayload) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            // item 0 succeeds at the RPC level but carries no search payload
            auto* no_payload = response->add_results();
            no_payload->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            // item 1 succeeds
            auto* ok = response->add_results();
            ok->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(ok->mutable_search());
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest()).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 2);

    EXPECT_FALSE(response.Results()[0].Ok());
    EXPECT_FALSE(response.Results()[0].HasSearch());
    EXPECT_EQ(response.Results()[0].GetStatus().Code(), milvus::StatusCode::UNKNOWN_ERROR);
    EXPECT_NE(response.Results()[0].GetStatus().Message().find("succeeded without a search result payload"),
              std::string::npos);

    EXPECT_TRUE(response.Results()[1].Ok());
    EXPECT_TRUE(response.Results()[1].HasSearch());
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlIsolatesSearchConversionFailures) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            // item 0 carries malformed search data: num_queries=1 with no topks and no agg
            // buckets, so ConvertSearchResults fails client-side
            auto* bad = response->add_results();
            bad->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* bad_search = bad->mutable_search();
            bad_search->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* bad_results = bad_search->mutable_results();
            bad_results->set_num_queries(1);
            bad_results->set_primary_field_name("id");
            // item 1 succeeds
            auto* ok = response->add_results();
            ok->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(ok->mutable_search());
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest()).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 2);

    EXPECT_FALSE(response.Results()[0].Ok());
    EXPECT_FALSE(response.Results()[0].HasSearch());
    EXPECT_EQ(response.Results()[0].GetStatus().Code(), milvus::StatusCode::UNKNOWN_ERROR);
    EXPECT_NE(response.Results()[0].GetStatus().Message().find("do not contain topk for every query"),
              std::string::npos);

    EXPECT_TRUE(response.Results()[1].Ok());
    EXPECT_TRUE(response.Results()[1].HasSearch());
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlSurfacesAggregationBuckets) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* result = response->add_results();
            result->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(result->mutable_search());
            auto* agg_results = result->mutable_search()->mutable_results();
            agg_results->mutable_agg_topks()->Add(1);
            auto* bucket = agg_results->add_agg_buckets();
            bucket->set_count(7);
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 1);
    EXPECT_TRUE(response.Results()[0].Ok());
    EXPECT_TRUE(response.Results()[0].HasSearch());
    EXPECT_TRUE(response.Results()[0].HasAggregationBuckets());
    ASSERT_EQ(response.Results()[0].AggregationBuckets().size(), 1);
    ASSERT_EQ(response.Results()[0].AggregationBuckets().at(0).size(), 1);
    EXPECT_EQ(response.Results()[0].AggregationBuckets().at(0).at(0).count, 7);
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlIsolatesAggregationBucketMismatch) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            // item 0 carries malformed aggregation data: agg_topks count != num_queries
            auto* bad = response->add_results();
            bad->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(bad->mutable_search());
            auto* bad_agg = bad->mutable_search()->mutable_results();
            bad_agg->mutable_agg_topks()->Add(1);
            bad_agg->mutable_agg_topks()->Add(1);  // two entries, num_queries is 1
            auto* bad_bucket = bad_agg->add_agg_buckets();
            bad_bucket->set_count(7);
            // item 1 succeeds
            auto* ok = response->add_results();
            ok->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(ok->mutable_search());
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest()).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 2);

    EXPECT_FALSE(response.Results()[0].Ok());
    EXPECT_NE(response.Results()[0].GetStatus().Message().find("Aggregation aggTopks count"), std::string::npos);

    EXPECT_TRUE(response.Results()[1].Ok());
    EXPECT_TRUE(response.Results()[1].HasSearch());
}

TEST_F(UnconnectMilvusMockedTest, ExecuteDqlFallsBackToSchemaPrimaryKeyName) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, DescribeCollection(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const milvus::proto::milvus::DescribeCollectionRequest*,
                     milvus::proto::milvus::DescribeCollectionResponse* response) {
            auto* id = response->mutable_schema()->add_fields();
            id->set_name("id");
            id->set_data_type(milvus::proto::schema::DataType::Int64);
            id->set_is_primary_key(true);
            return ::grpc::Status{};
        });

    EXPECT_CALL(service_, ExecuteDQL(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::ExecuteDQLRequest* request,
                     ::milvus::proto::milvus::ExecuteDQLResponse* response) {
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            auto* result = response->add_results();
            result->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            FillMinimalV2SearchResults(result->mutable_search());
            // leave primary_field_name empty so the post handler falls back to the schema
            result->mutable_search()->mutable_results()->clear_primary_field_name();
            return ::grpc::Status{};
        });

    milvus::ExecuteDqlRequest request;
    request.WithMaxConcurrency(4).AddRequest(CreateV2SearchRequest());

    milvus::ExecuteDqlResponse response;
    auto status = client->ExecuteDql(request, response);
    EXPECT_TRUE(status.IsOk()) << status.Message();
    ASSERT_EQ(response.Results().size(), 1);
    EXPECT_TRUE(response.Results()[0].Ok());
    EXPECT_TRUE(response.Results()[0].HasSearch());
    EXPECT_EQ(response.Results()[0].Search().Results().size(), 1u);
}

TEST_F(UnconnectMilvusMockedTest, HybridSearchRlsContext) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, HybridSearch(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::HybridSearchRequest* request,
                     ::milvus::proto::milvus::SearchResults* response) {
            EXPECT_EQ(request->rls_principal(), "alice");
            EXPECT_TRUE(request->skip_rls());
            FillMinimalV2SearchResults(response);
            return ::grpc::Status{};
        });

    auto request = CreateV2HybridSearchRequest();
    request.WithRLSPrincipal("alice").WithSkipRLS(true);
    milvus::HybridSearchResponse response;
    auto status = client->HybridSearch(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, QueryTimeFields) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::QueryRequest* request,
                     ::milvus::proto::milvus::QueryResults* response) {
            bool found = false;
            for (const auto& kv : request->query_params()) {
                if (kv.key() == "time_fields") {
                    EXPECT_EQ(kv.value(), "year, month, day");
                    found = true;
                }
            }
            EXPECT_TRUE(found);
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            return ::grpc::Status{};
        });

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithTimeFields("year, month, day");
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, QueryFunctionChainGrepOnWire) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::QueryRequest* request,
                     ::milvus::proto::milvus::QueryResults* response) {
            EXPECT_EQ(request->collection_name(), "foo");
            if (request->function_chains_size() != 1) {
                ADD_FAILURE() << "Expected one function chain, got " << request->function_chains_size();
                return ::grpc::Status{};
            }
            const auto& chain = request->function_chains(0);
            EXPECT_EQ(chain.stage(), ::milvus::proto::schema::FunctionChainStage::FunctionChainStageQueryScan);
            if (chain.ops_size() != 1) {
                ADD_FAILURE() << "Expected one op, got " << chain.ops_size();
                return ::grpc::Status{};
            }
            EXPECT_EQ(chain.ops(0).op(), "grep");
            if (chain.ops(0).inputs_size() != 1) {
                ADD_FAILURE() << "Expected one input";
                return ::grpc::Status{};
            }
            EXPECT_EQ(chain.ops(0).inputs(0), "text");
            if (chain.ops(0).outputs_size() != 1) {
                ADD_FAILURE() << "Expected one output";
                return ::grpc::Status{};
            }
            EXPECT_EQ(chain.ops(0).outputs(0), "matches");
            EXPECT_EQ(chain.ops(0).params().at("arguments").string_value(), "-i -e 'timeout'");
            if (chain.output_columns_size() != 1) {
                ADD_FAILURE() << "Expected one output column, got " << chain.output_columns_size();
                return ::grpc::Status{};
            }
            EXPECT_EQ(chain.output_columns(0), "matches");
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            return ::grpc::Status{};
        });

    milvus::FunctionChain chain(milvus::FunctionChainStage::QUERY_SCAN, "grep_chain");
    chain.Grep("text", "-i -e 'timeout'");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, GrepFacadeBuildsQueryScanChainOnWire) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::QueryRequest* request,
                     ::milvus::proto::milvus::QueryResults* response) {
            EXPECT_EQ(request->collection_name(), "foo");
            if (request->function_chains_size() != 1) {
                ADD_FAILURE() << "Expected one function chain, got " << request->function_chains_size();
                return ::grpc::Status{};
            }
            const auto& chain = request->function_chains(0);
            EXPECT_EQ(chain.stage(), ::milvus::proto::schema::FunctionChainStage::FunctionChainStageQueryScan);
            EXPECT_EQ(chain.name(), "grep");
            if (chain.ops_size() != 1) {
                ADD_FAILURE() << "Expected one op, got " << chain.ops_size();
                return ::grpc::Status{};
            }
            EXPECT_EQ(chain.ops(0).op(), "grep");
            EXPECT_EQ(chain.ops(0).inputs(0), "text");
            EXPECT_EQ(chain.ops(0).outputs(0), "matches");
            EXPECT_EQ(chain.ops(0).params().at("arguments").string_value(), "-i -e 'milvus'");
            if (chain.output_columns_size() != 1) {
                ADD_FAILURE() << "Expected one output column, got " << chain.output_columns_size();
                return ::grpc::Status{};
            }
            EXPECT_EQ(chain.output_columns(0), "matches");
            bool found_limit = false;
            for (const auto& kv : request->query_params()) {
                if (kv.key() == "limit") {
                    EXPECT_EQ(kv.value(), "10");
                    found_limit = true;
                }
            }
            EXPECT_TRUE(found_limit);
            // return a JSON "matches" column so the response path exposes the exported column
            ::milvus::proto::schema::FieldData field;
            field.set_field_name("matches");
            field.set_type(::milvus::proto::schema::DataType::JSON);
            auto* json_scalars = field.mutable_scalars()->mutable_json_data();
            json_scalars->add_data(R"({"line_number":1,"content":"a milvus line"})");
            *response->mutable_fields_data()->Add() = std::move(field);
            response->add_output_fields("matches");
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            return ::grpc::Status{};
        });

    milvus::GrepRequest request;
    request.WithCollectionName("foo").WithTextField("text").WithArgs("-i -e 'milvus'").WithLimit(10);

    milvus::QueryResponse response;
    auto status = client->Grep(request, response);
    EXPECT_TRUE(status.IsOk());
    ASSERT_EQ(response.Results().GetRowCount(), 1u);
    milvus::EntityRow row;
    status = response.Results().OutputRow(0, row);
    EXPECT_TRUE(status.IsOk());
    ASSERT_TRUE(row.contains("matches"));
    EXPECT_EQ(row["matches"]["line_number"], 1);
}

TEST_F(UnconnectMilvusMockedTest, GrepFacadeRejectsInvalidRequest) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::GrepRequest request;
    request.WithCollectionName("foo");
    milvus::QueryResponse response;
    auto status = client->Grep(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsNonQueryScanFunctionChain) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(5);

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsMultipleQueryScanFunctionChains) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain_a(milvus::FunctionChainStage::QUERY_SCAN, "chain_a");
    chain_a.Grep("text", "-i -e 'timeout'");
    milvus::FunctionChain chain_b(milvus::FunctionChainStage::QUERY_SCAN, "chain_b");
    chain_b.Grep("text", "-i -e 'error'");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain_a, chain_b});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("At most one QUERY_SCAN"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsQueryScanFunctionChainWithoutOps) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::QUERY_SCAN, "empty_chain");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("at least one op"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsUnnamedChainWithOutputColumns) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::QUERY_SCAN);
    chain.Grep("text", "-i -e 'timeout'", "matches");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("output_columns require a named QUERY_SCAN chain"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsNonQueryScanChainWithOutputColumns) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.WithOutputColumns({"matches"});

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("output_columns require a named QUERY_SCAN chain"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsDuplicateOutputColumns) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::QUERY_SCAN, "grep_chain");
    chain.Grep("text", "-i -e 'timeout'", "matches");
    chain.AddOutputColumn("matches");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("output_columns must be unique"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsReservedOutputColumnName) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::QUERY_SCAN, "grep_chain");
    chain.Grep("text", "-i -e 'timeout'", "matches");
    chain.AddOutputColumn("_original_idx");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("reserved name: _original_idx"), std::string::npos);
}


TEST_F(UnconnectMilvusMockedTest, SearchRejectsGrepOutsideQueryScanStage) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Grep("text", "-i -e 'timeout'", "matches");

    auto request = CreateV2SearchRequest();
    request.WithFunctionChains({chain});
    milvus::SearchResponse response;
    auto status = client->Search(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("grep op is only supported in a QUERY_SCAN"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, QueryRejectsEmptyGrepInput) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    milvus::FunctionChain chain(milvus::FunctionChainStage::QUERY_SCAN, "grep_chain");
    chain.Grep("", "-i -e 'timeout'", "matches");

    milvus::QueryRequest request;
    request.WithCollectionName("foo").WithFilter("id > 0").WithFunctionChains({chain});
    milvus::QueryResponse response;
    auto status = client->Query(request, response);
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("input column name cannot be empty"), std::string::npos);
}

TEST_F(UnconnectMilvusMockedTest, SearchTimeFields) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, Search(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::SearchRequest* request,
                     ::milvus::proto::milvus::SearchResults* response) {
            bool found = false;
            for (const auto& kv : request->search_params()) {
                if (kv.key() == "time_fields") {
                    EXPECT_EQ(kv.value(), "year, month, day");
                    found = true;
                }
            }
            EXPECT_TRUE(found);
            FillMinimalV2SearchResults(response);
            return ::grpc::Status{};
        });

    auto request = CreateV2SearchRequest();
    request.WithTimeFields("year, month, day");
    milvus::SearchResponse response;
    auto status = client->Search(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, HybridSearchTimeFields) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    EXPECT_CALL(service_, HybridSearch(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::HybridSearchRequest* request,
                     ::milvus::proto::milvus::SearchResults* response) {
            bool found = false;
            for (const auto& kv : request->rank_params()) {
                if (kv.key() == "time_fields") {
                    EXPECT_EQ(kv.value(), "year, month, day");
                    found = true;
                }
            }
            EXPECT_TRUE(found);
            FillMinimalV2SearchResults(response);
            return ::grpc::Status{};
        });

    auto request = CreateV2HybridSearchRequest();
    request.WithTimeFields("year, month, day");
    milvus::HybridSearchResponse response;
    auto status = client->HybridSearch(request, response);
    EXPECT_TRUE(status.IsOk());
}

TEST_F(UnconnectMilvusMockedTest, GetTimeFields) {
    auto client = CreateConnectedV2Client(service_, server_.ListenPort());

    const std::string collection_name = "get_time_fields";
    milvus::CollectionSchema schema(collection_name);
    schema.AddField(milvus::FieldSchema("id", milvus::DataType::INT64, "", true, false));
    EXPECT_CALL(
        service_,
        DescribeCollection(
            _, Property(&milvus::proto::milvus::DescribeCollectionRequest::collection_name, collection_name), _))
        .WillOnce([&schema](::grpc::ServerContext*, const ::milvus::proto::milvus::DescribeCollectionRequest*,
                            ::milvus::proto::milvus::DescribeCollectionResponse* response) {
            response->set_collectionid(100);
            milvus::ConvertCollectionSchema(schema, *response->mutable_schema());
            return ::grpc::Status{};
        });

    EXPECT_CALL(service_, Query(_, _, _))
        .WillOnce([](::grpc::ServerContext*, const ::milvus::proto::milvus::QueryRequest* request,
                     ::milvus::proto::milvus::QueryResults* response) {
            bool found = false;
            for (const auto& kv : request->query_params()) {
                if (kv.key() == "time_fields") {
                    EXPECT_EQ(kv.value(), "year, month, day");
                    found = true;
                }
            }
            EXPECT_TRUE(found);
            response->mutable_status()->set_code(milvus::proto::common::ErrorCode::Success);
            return ::grpc::Status{};
        });

    milvus::GetRequest request;
    request.WithCollectionName(collection_name).WithIDs(std::vector<int64_t>{1});
    request.AddExtraParam("time_fields", "year, month, day");
    milvus::GetResponse response;
    auto status = client->Get(request, response);
    EXPECT_TRUE(status.IsOk());
}
