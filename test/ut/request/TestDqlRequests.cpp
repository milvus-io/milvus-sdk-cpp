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

#include "milvus/MilvusClientV2.h"
#include "milvus/request/dql/QueryIteratorRequest.h"

class QueryRequestTest : public ::testing::Test {};

TEST_F(QueryRequestTest, GettersAndSetters) {
    milvus::QueryRequest req;

    req.WithCollectionName("query_coll");
    EXPECT_EQ(req.CollectionName(), "query_coll");

    req.AddPartitionName("p1");
    EXPECT_EQ(req.PartitionNames().size(), 1);
    EXPECT_TRUE(req.PartitionNames().count("p1"));

    req.AddOutputField("field1");
    req.AddOutputField("field2");
    EXPECT_EQ(req.OutputFields().size(), 2);

    req.WithFilter("id > 10");
    EXPECT_EQ(req.Filter(), "id > 10");

    req.WithIDs({1, 2, 3});
    EXPECT_TRUE(req.IDs().IsIntegerID());
    EXPECT_EQ(req.IDs().IntIDArray(), (std::vector<int64_t>{1, 2, 3}));

    milvus::QueryRequest string_id_req;
    string_id_req.WithIDs(std::vector<std::string>{"a", "b"});
    EXPECT_FALSE(string_id_req.IDs().IsIntegerID());
    EXPECT_EQ(string_id_req.IDs().StrIDArray(), (std::vector<std::string>{"a", "b"}));

    req.WithLimit(100);
    EXPECT_EQ(req.Limit(), 100);

    req.WithOffset(50);
    EXPECT_EQ(req.Offset(), 50);

    req.WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::STRONG);

    nlohmann::json tmpl = 10;
    req.AddFilterTemplate("threshold", tmpl);
    EXPECT_EQ(req.FilterTemplates().size(), 1);

    req.WithIgnoreGrowing(true);
    EXPECT_TRUE(req.IgnoreGrowing());

    req.AddExtraParam("hints", "segcore");
    EXPECT_EQ(req.ExtraParams().at("hints"), "segcore");

    // TimeFields
    EXPECT_TRUE(req.TimeFields().empty());
    req.WithTimeFields("year, month, day");
    EXPECT_EQ(req.TimeFields(), "year, month, day");
    EXPECT_EQ(req.ExtraParams().at("time_fields"), "year, month, day");
    req.SetTimeFields("year,month");
    EXPECT_EQ(req.TimeFields(), "year,month");
    req.SetTimeFields("");
    EXPECT_TRUE(req.TimeFields().empty());
    EXPECT_TRUE(req.ExtraParams().find("time_fields") == req.ExtraParams().end());

    req.WithGroupByFields({"brand", "category"});
    EXPECT_EQ(req.GroupByFields(), (std::vector<std::string>{"brand", "category"}));
    EXPECT_EQ(req.ExtraParams().at("group_by_fields"), "brand,category");

    req.WithGroupByFields({"brand", " category "});
    EXPECT_EQ(req.GroupByFields(), (std::vector<std::string>{"brand", "category"}));

    req.WithGroupByFields({});
    EXPECT_TRUE(req.GroupByFields().empty());
    EXPECT_TRUE(req.ExtraParams().find("group_by_fields") == req.ExtraParams().end());

    milvus::QueryRequest raw_group_req;
    raw_group_req.AddExtraParam("group_by_fields", "brand, category");
    EXPECT_EQ(raw_group_req.GroupByFields(), (std::vector<std::string>{"brand", "category"}));

    req.AddOrderByField(milvus::OrderByField("price"));
    ASSERT_EQ(req.OrderByFields().size(), 1);
    EXPECT_EQ(req.OrderByFields().at(0).FieldName(), "price");

    auto& order_ref = req.WithOrderByFields({
        milvus::OrderByField("rating", milvus::AggregationDirection::DESC),
    });
    EXPECT_EQ(&order_ref, &req);
    ASSERT_EQ(req.OrderByFields().size(), 1);
    EXPECT_EQ(req.OrderByFields().at(0).Direction(), milvus::AggregationDirection::DESC);

    // Plain setters
    req.SetOffset(25);
    EXPECT_EQ(req.Offset(), 25);
    req.SetIgnoreGrowing(false);
    EXPECT_FALSE(req.IgnoreGrowing());
    std::unordered_map<std::string, nlohmann::json> tmpls;
    tmpls["threshold"] = 100;
    req.SetFilterTemplates(std::move(tmpls));
    ASSERT_EQ(req.FilterTemplates().size(), 1);
    EXPECT_EQ(req.FilterTemplates().at("threshold"), 100);
    std::vector<milvus::OrderByField> order_fields{milvus::OrderByField("price")};
    req.SetOrderByFields(std::move(order_fields));
    ASSERT_EQ(req.OrderByFields().size(), 1);
    EXPECT_EQ(req.OrderByFields().at(0).FieldName(), "price");
}

TEST_F(QueryRequestTest, DQLRequestBaseMethods) {
    milvus::QueryRequest req;

    // DatabaseName
    EXPECT_TRUE(req.DatabaseName().empty());
    req.SetDatabaseName("test_db");
    EXPECT_EQ(req.DatabaseName(), "test_db");

    milvus::QueryRequest req2;
    req2.WithDatabaseName("db2");
    EXPECT_EQ(req2.DatabaseName(), "db2");

    // WithPartitionNames (bulk set)
    std::set<std::string> parts{"p1", "p2", "p3"};
    req.WithPartitionNames(std::move(parts));
    EXPECT_EQ(req.PartitionNames().size(), 3);
    EXPECT_TRUE(req.PartitionNames().count("p2"));

    // SetPartitionNames
    std::set<std::string> parts2{"x1"};
    req.SetPartitionNames(std::move(parts2));
    EXPECT_EQ(req.PartitionNames().size(), 1);
    EXPECT_TRUE(req.PartitionNames().count("x1"));

    // SetOutputFields / WithOutputFields (bulk set)
    std::set<std::string> fields{"f1", "f2"};
    req.SetOutputFields(std::move(fields));
    EXPECT_EQ(req.OutputFields().size(), 2);
    EXPECT_TRUE(req.OutputFields().count("f1"));

    std::set<std::string> fields2{"a", "b", "c"};
    req.WithOutputFields(std::move(fields2));
    EXPECT_EQ(req.OutputFields().size(), 3);
    EXPECT_TRUE(req.OutputFields().count("c"));

    // SetConsistencyLevel
    req.SetConsistencyLevel(milvus::ConsistencyLevel::SESSION);
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::SESSION);

    // SetCollectionName
    req.SetCollectionName("another_coll");
    EXPECT_EQ(req.CollectionName(), "another_coll");
}

TEST_F(QueryRequestTest, RlsContext) {
    milvus::QueryRequest req;

    EXPECT_TRUE(req.RLSPrincipal().empty());
    EXPECT_FALSE(req.SkipRLS());

    req.WithRLSPrincipal("alice");
    EXPECT_EQ(req.RLSPrincipal(), "alice");

    req.WithSkipRLS(true);
    EXPECT_TRUE(req.SkipRLS());

    req.SetRLSPrincipal("bob");
    req.SetSkipRLS(false);
    EXPECT_EQ(req.RLSPrincipal(), "bob");
    EXPECT_FALSE(req.SkipRLS());
}

class GetRequestTest : public ::testing::Test {};

TEST_F(GetRequestTest, GettersAndSetters) {
    milvus::GetRequest req;

    req.WithCollectionName("get_coll");
    EXPECT_EQ(req.CollectionName(), "get_coll");

    req.AddOutputField("name");
    EXPECT_EQ(req.OutputFields().size(), 1);

    // Int64 IDs
    std::vector<int64_t> int_ids{1, 2, 3};
    req.WithIDs(std::move(int_ids));
    EXPECT_TRUE(req.IDs().IsIntegerID());
    EXPECT_EQ(req.IDs().IntIDArray().size(), 3);

    // String IDs
    milvus::GetRequest req2;
    std::vector<std::string> str_ids{"a", "b"};
    req2.WithIDs(std::move(str_ids));
    EXPECT_FALSE(req2.IDs().IsIntegerID());
    EXPECT_EQ(req2.IDs().StrIDArray().size(), 2);

    req.WithConsistencyLevel(milvus::ConsistencyLevel::SESSION);
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::SESSION);

    // AddExtraParam (fluent, writes into the shared ExtraParams map)
    EXPECT_TRUE(req.ExtraParams().empty());
    auto& ref = req.AddExtraParam("timezone", "America/Chicago");
    EXPECT_EQ(&ref, &req);
    EXPECT_EQ(req.ExtraParams().at("timezone"), "America/Chicago");
    EXPECT_EQ(req.ExtraParams().size(), 1);
}

TEST_F(GetRequestTest, DQLRequestBaseMethods) {
    milvus::GetRequest req;

    req.WithDatabaseName("db1");
    EXPECT_EQ(req.DatabaseName(), "db1");

    req.SetDatabaseName("db2");
    EXPECT_EQ(req.DatabaseName(), "db2");

    std::set<std::string> parts{"p1", "p2"};
    req.WithPartitionNames(std::move(parts));
    EXPECT_EQ(req.PartitionNames().size(), 2);

    std::set<std::string> fields{"f1", "f2"};
    req.SetOutputFields(std::move(fields));
    EXPECT_EQ(req.OutputFields().size(), 2);

    std::set<std::string> fields2{"a"};
    req.WithOutputFields(std::move(fields2));
    EXPECT_EQ(req.OutputFields().size(), 1);
}

TEST_F(GetRequestTest, RlsContext) {
    milvus::GetRequest req;

    EXPECT_TRUE(req.RLSPrincipal().empty());
    EXPECT_FALSE(req.SkipRLS());

    req.WithRLSPrincipal("alice").WithSkipRLS(true);
    EXPECT_EQ(req.RLSPrincipal(), "alice");
    EXPECT_TRUE(req.SkipRLS());

    req.SetRLSPrincipal("bob");
    req.SetSkipRLS(false);
    EXPECT_EQ(req.RLSPrincipal(), "bob");
    EXPECT_FALSE(req.SkipRLS());
}

class SearchRequestTest : public ::testing::Test {};

namespace {

milvus::SearchRequest
CreateAggregationSearchRequest() {
    auto aggregation = std::make_shared<milvus::SearchAggregation>(std::vector<std::string>{"category"}, 5);
    milvus::SearchRequest request;
    request.WithCollectionName("search_coll").WithLimit(10).AddFloatVector({0.1f, 0.2f});
    request.WithSearchAggregation(aggregation);
    return request;
}

}  // namespace

TEST_F(SearchRequestTest, GettersAndSetters) {
    milvus::SearchRequest req;

    req.WithCollectionName("search_coll");
    EXPECT_EQ(req.CollectionName(), "search_coll");

    req.AddPartitionName("p1");
    EXPECT_EQ(req.PartitionNames().size(), 1);

    req.AddOutputField("field1");
    EXPECT_EQ(req.OutputFields().size(), 1);

    req.WithFilter("color == 'red'");
    EXPECT_EQ(req.Filter(), "color == 'red'");

    req.WithLimit(10);
    EXPECT_EQ(req.Limit(), 10);

    req.WithAnnsField("embedding");
    EXPECT_EQ(req.AnnsField(), "embedding");

    req.WithMetricType(milvus::MetricType::L2);
    EXPECT_EQ(req.MetricType(), milvus::MetricType::L2);

    req.AddExtraParam("nprobe", "16");
    EXPECT_EQ(req.ExtraParams().at("nprobe"), "16");

    req.WithRangeFilter(0.5);
    EXPECT_NEAR(req.RangeFilter(), 0.5, 0.001);

    req.WithRadius(1.0);
    EXPECT_NEAR(req.Radius(), 1.0, 0.001);

    req.WithOffset(5);
    EXPECT_EQ(req.Offset(), 5);

    req.WithGroupByField("category");
    EXPECT_EQ(req.GroupByField(), "category");

    req.WithGroupSize(3);
    EXPECT_EQ(req.GroupSize(), 3);

    req.WithStrictGroupSize(true);
    EXPECT_TRUE(req.StrictGroupSize());

    req.WithConsistencyLevel(milvus::ConsistencyLevel::BOUNDED);
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::BOUNDED);

    nlohmann::json tmpl = "red";
    req.AddFilterTemplate("color_val", tmpl);
    EXPECT_EQ(req.FilterTemplates().size(), 1);

    req.WithIgnoreGrowing(true);
    EXPECT_TRUE(req.IgnoreGrowing());

    req.AddOrderByField(milvus::OrderByField("price"));
    ASSERT_EQ(req.OrderByFields().size(), 1);
    EXPECT_EQ(req.OrderByFields().at(0).FieldName(), "price");

    auto& order_ref = req.WithOrderByFields({
        milvus::OrderByField("rating", milvus::AggregationDirection::DESC),
    });
    EXPECT_EQ(&order_ref, &req);
    ASSERT_EQ(req.OrderByFields().size(), 1);
    EXPECT_EQ(req.OrderByFields().at(0).Direction(), milvus::AggregationDirection::DESC);

    // AddFloatVector
    std::vector<float> float_vec{1.0f, 2.0f, 3.0f};
    req.AddFloatVector(float_vec);
    EXPECT_NE(req.TargetVectors(), nullptr);

    auto highlighter = std::make_shared<milvus::LexicalHighlighter>();
    highlighter->AddHighlightQuery("term", "text", "milvus").WithHighlightSearchText(true).AddPreTag("<em>");
    req.WithHighlighter(highlighter);
    EXPECT_EQ(req.GetHighlighter(), highlighter);

    // AddBinaryVector
    milvus::SearchRequest req2;
    std::vector<uint8_t> bin_vec{0x01, 0x02};
    req2.AddBinaryVector(bin_vec);
    EXPECT_NE(req2.TargetVectors(), nullptr);

    // Plain setters
    req.SetOffset(3);
    EXPECT_EQ(req.Offset(), 3);
    req.SetRoundDecimal(2);
    EXPECT_EQ(req.RoundDecimal(), 2);
    req.SetIgnoreGrowing(false);
    EXPECT_FALSE(req.IgnoreGrowing());
    req.SetGroupSize(4);
    EXPECT_EQ(req.GroupSize(), 4);
    req.SetStrictGroupSize(false);
    EXPECT_FALSE(req.StrictGroupSize());
    std::vector<milvus::OrderByField> order_fields{milvus::OrderByField("price")};
    req.SetOrderByFields(std::move(order_fields));
    ASSERT_EQ(req.OrderByFields().size(), 1);
    EXPECT_EQ(req.OrderByFields().at(0).FieldName(), "price");
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    std::vector<milvus::FunctionChain> chains{chain};
    req.SetFunctionChains(std::move(chains));
    ASSERT_EQ(req.FunctionChains().size(), 1);
    EXPECT_EQ(req.FunctionChains().at(0).Name(), "chain");
    auto highlighter2 = std::make_shared<milvus::LexicalHighlighter>();
    req.SetHighlighter(highlighter2);
    EXPECT_EQ(req.GetHighlighter(), highlighter2);
    auto aggregation = std::make_shared<milvus::SearchAggregation>(std::vector<std::string>{"category"}, 5);
    req.SetSearchAggregation(aggregation);
    EXPECT_EQ(req.GetSearchAggregation(), aggregation);
}

TEST_F(SearchRequestTest, IDs) {
    milvus::SearchRequest int_req;
    auto& int_ref = int_req.WithIDs({1, 2, 3});
    EXPECT_EQ(&int_ref, &int_req);
    EXPECT_TRUE(int_req.IDs().IsIntegerID());
    EXPECT_EQ(int_req.IDs().IntIDArray(), (std::vector<int64_t>{1, 2, 3}));
    EXPECT_TRUE(int_req.Validate().IsOk());

    milvus::SearchRequest str_req;
    str_req.SetIDs(std::vector<std::string>{"a", "b"});
    EXPECT_FALSE(str_req.IDs().IsIntegerID());
    EXPECT_EQ(str_req.IDs().StrIDArray(), (std::vector<std::string>{"a", "b"}));
    EXPECT_TRUE(str_req.Validate().IsOk());
}

TEST_F(SearchRequestTest, IDsAndVectorsAreMutuallyExclusive) {
    milvus::SearchRequest req;
    req.WithIDs({1, 2}).AddFloatVector({0.1f, 0.2f});

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Only one of IDs or target vectors can be provided");
}

TEST_F(SearchRequestTest, FunctionChainRejectsNonPositiveLimit) {
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(0, 0);

    milvus::SearchRequest req;
    req.WithIDs({1, 2}).WithFunctionChains({chain});

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Function chain limit must be greater than 0");
}

TEST_F(SearchRequestTest, FunctionChainRejectsNegativeOffset) {
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(10, -1);

    milvus::SearchRequest req;
    req.WithIDs({1, 2}).WithFunctionChains({chain});

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Function chain offset must be greater than or equal to 0");
}

TEST_F(SearchRequestTest, WithHighlighter) {
    milvus::SearchRequest req;
    auto highlighter = std::make_shared<milvus::SemanticHighlighter>();
    highlighter->AddQuery("milvus sdk").AddInputField("text").AddPreTag("<b>").AddPostTag("</b>");

    auto& ref = req.WithHighlighter(highlighter);
    EXPECT_EQ(&ref, &req);
    EXPECT_EQ(req.GetHighlighter(), highlighter);
    EXPECT_EQ(req.GetHighlighter()->HighlightType(), "Semantic");
}

TEST_F(SearchRequestTest, WithExtraParams) {
    milvus::SearchRequest req;
    std::unordered_map<std::string, std::string> params{{"nprobe", "16"}, {"ef", "64"}};
    auto& ref = req.WithExtraParams(params);
    EXPECT_EQ(&ref, &req);
    EXPECT_EQ(req.ExtraParams().at("nprobe"), "16");
    EXPECT_EQ(req.ExtraParams().at("ef"), "64");
}

TEST_F(SearchRequestTest, WithRoundDecimal) {
    milvus::SearchRequest req;
    auto& ref = req.WithRoundDecimal(3);
    EXPECT_EQ(req.RoundDecimal(), 3);
    EXPECT_EQ(&ref, &req);
}

TEST_F(SearchRequestTest, SetGroupByField) {
    milvus::SearchRequest req;
    req.SetGroupByField("category");
    EXPECT_EQ(req.GroupByField(), "category");
}

TEST_F(SearchRequestTest, DelegatesOrderByFieldNameValidationToServer) {
    milvus::SearchRequest req;
    req.WithCollectionName("search_coll").WithLimit(10).AddFloatVector({0.1f, 0.2f});
    req.AddOrderByField(milvus::OrderByField("bad:field"));

    EXPECT_TRUE(req.Validate().IsOk());
}

TEST_F(SearchRequestTest, SearchAggregation) {
    auto top_hits = std::make_shared<milvus::AggregationTopHits>(2);
    top_hits->AddSort({"_score", milvus::AggregationDirection::DESC});

    auto sub_aggregation = std::make_shared<milvus::SearchAggregation>(std::vector<std::string>{"brand"}, 3);
    auto aggregation = std::make_shared<milvus::SearchAggregation>(std::vector<std::string>{"category", "region"}, 5);
    aggregation->AddMetric("doc_count", {milvus::AggregationMetricOp::COUNT, "*"})
        .AddMetric("avg_score", {milvus::AggregationMetricOp::AVG, "score"})
        .AddOrder({"doc_count", milvus::AggregationDirection::DESC})
        .WithTopHits(top_hits)
        .WithSubAggregation(sub_aggregation);

    milvus::SearchRequest request;
    request.WithCollectionName("search_coll").WithLimit(10).AddFloatVector({0.1f, 0.2f});
    request.WithSearchAggregation(aggregation);

    EXPECT_EQ(request.GetSearchAggregation(), aggregation);
    EXPECT_TRUE(request.Validate().IsOk());

    request.WithGroupByField("category");
    auto status = request.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);

    auto raw_request = CreateAggregationSearchRequest();
    raw_request.AddExtraParam("group_by_field", "category");
    status = raw_request.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(SearchRequestTest, SearchAggregationAllowsOffset) {
    auto typed_request = CreateAggregationSearchRequest();
    typed_request.WithOffset(1);
    EXPECT_TRUE(typed_request.Validate().IsOk());

    auto raw_request = CreateAggregationSearchRequest();
    raw_request.AddExtraParam("offset", "1");
    EXPECT_TRUE(raw_request.Validate().IsOk());

    auto zero_offset_request = CreateAggregationSearchRequest();
    zero_offset_request.WithOffset(0);
    EXPECT_TRUE(zero_offset_request.Validate().IsOk());
}

TEST_F(SearchRequestTest, SearchAggregationAllowsRawGroupByFields) {
    auto request = CreateAggregationSearchRequest();
    request.AddExtraParam("group_by_fields", "category,region");
    EXPECT_TRUE(request.Validate().IsOk());
}

TEST_F(SearchRequestTest, SearchAggregationAllowsGroupSize) {
    auto typed_request = CreateAggregationSearchRequest();
    typed_request.WithGroupSize(2);
    EXPECT_TRUE(typed_request.Validate().IsOk());

    auto raw_request = CreateAggregationSearchRequest();
    raw_request.AddExtraParam("group_size", "2");
    EXPECT_TRUE(raw_request.Validate().IsOk());
}

TEST_F(SearchRequestTest, SearchAggregationAllowsStrictGroupSize) {
    auto typed_request = CreateAggregationSearchRequest();
    typed_request.WithStrictGroupSize(true);
    EXPECT_TRUE(typed_request.Validate().IsOk());

    auto raw_request = CreateAggregationSearchRequest();
    raw_request.AddExtraParam("strict_group_size", "true");
    EXPECT_TRUE(raw_request.Validate().IsOk());
}

TEST_F(SearchRequestTest, SearchAggregationAllowsHighlighter) {
    auto request = CreateAggregationSearchRequest();
    request.WithHighlighter(std::make_shared<milvus::LexicalHighlighter>());
    EXPECT_TRUE(request.Validate().IsOk());
}

TEST_F(SearchRequestTest, DQLRequestBaseMethods) {
    milvus::SearchRequest req;

    req.WithDatabaseName("db1");
    EXPECT_EQ(req.DatabaseName(), "db1");

    req.SetDatabaseName("db2");
    EXPECT_EQ(req.DatabaseName(), "db2");

    std::set<std::string> parts{"p1", "p2"};
    req.WithPartitionNames(std::move(parts));
    EXPECT_EQ(req.PartitionNames().size(), 2);

    std::set<std::string> fields{"f1", "f2"};
    req.SetOutputFields(std::move(fields));
    EXPECT_EQ(req.OutputFields().size(), 2);

    std::set<std::string> fields2{"a"};
    req.WithOutputFields(std::move(fields2));
    EXPECT_EQ(req.OutputFields().size(), 1);

    req.SetCollectionName("coll2");
    EXPECT_EQ(req.CollectionName(), "coll2");

    req.SetConsistencyLevel(milvus::ConsistencyLevel::BOUNDED);
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::BOUNDED);
}

TEST_F(SearchRequestTest, SearchRequestBaseAllVectorTypes) {
    // Test all vector Add methods through SearchRequest (covers SearchRequestBase + SearchRequestVectorAssigner)

    // AddBinaryVector (string)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("bin_field");
        std::string bin_str(4, '\xFF');
        req.AddBinaryVector(bin_str);
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddBinaryVector (uint8)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("bin_field");
        req.AddBinaryVector(std::vector<uint8_t>{0xFF, 0x00, 0xAB, 0xCD});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddFloat16Vector (binary)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("fp16_field");
        req.AddFloat16Vector(std::vector<uint16_t>{0x3C00, 0x4000, 0x4200, 0x4400});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddFloat16Vector (float auto-convert)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("fp16_field");
        req.AddFloat16Vector(std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddBFloat16Vector (binary)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("bf16_field");
        req.AddBFloat16Vector(std::vector<uint16_t>{0x3F80, 0x4000});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddBFloat16Vector (float auto-convert)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("bf16_field");
        req.AddBFloat16Vector(std::vector<float>{1.0f, 2.0f});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddSparseVector (map)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("sparse_field");
        std::map<uint32_t, float> sparse = {{1, 0.1f}, {5, 0.2f}};
        req.AddSparseVector(sparse);
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddSparseVector (json)
    {
        milvus::SearchRequest req;
        req.WithAnnsField("sparse_field");
        req.AddSparseVector(nlohmann::json{{"1", 0.1}, {"5", 0.2}});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddEmbeddedText
    {
        milvus::SearchRequest req;
        req.WithAnnsField("text_field");
        req.AddEmbeddedText("hello world");
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddInt8Vector
    {
        milvus::SearchRequest req;
        req.WithAnnsField("int8_field");
        req.AddInt8Vector(std::vector<int8_t>{1, -2, 3, -4});
        EXPECT_NE(req.TargetVectors(), nullptr);
    }

    // AddEmbeddingList float
    {
        milvus::SearchRequest req;
        req.WithAnnsField("struct_field");
        milvus::EmbeddingList emb;
        emb.AddFloatVector({1.0f, 2.0f, 3.0f});
        req.AddEmbeddingList(std::move(emb));
        EXPECT_EQ(req.EmbeddingLists().size(), 1);
    }

    // AddEmbeddingList binary
    {
        milvus::SearchRequest req;
        req.WithAnnsField("struct_field");
        milvus::EmbeddingList emb;
        emb.AddBinaryVector(std::vector<uint8_t>{0x01, 0x02});
        req.AddEmbeddingList(std::move(emb));
        EXPECT_EQ(req.EmbeddingLists().size(), 1);
    }

    // AddEmbeddingList float16
    {
        milvus::SearchRequest req;
        req.WithAnnsField("struct_field");
        milvus::EmbeddingList emb;
        emb.AddFloat16Vector(std::vector<float>{1.0f, 2.0f, 3.0f});
        req.AddEmbeddingList(std::move(emb));
        EXPECT_EQ(req.EmbeddingLists().size(), 1);
    }

    // AddEmbeddingList bfloat16
    {
        milvus::SearchRequest req;
        req.WithAnnsField("struct_field");
        milvus::EmbeddingList emb;
        emb.AddBFloat16Vector(std::vector<float>{1.0f, 2.0f, 3.0f});
        req.AddEmbeddingList(std::move(emb));
        EXPECT_EQ(req.EmbeddingLists().size(), 1);
    }

    // AddEmbeddingList int8
    {
        milvus::SearchRequest req;
        req.WithAnnsField("struct_field");
        milvus::EmbeddingList emb;
        emb.AddInt8Vector(std::vector<int8_t>{1, -2, 3});
        req.AddEmbeddingList(std::move(emb));
        EXPECT_EQ(req.EmbeddingLists().size(), 1);
    }
}

TEST_F(SearchRequestTest, AddEmbeddingListTypeValidation) {
    milvus::SearchRequest req;
    req.WithAnnsField("struct_field");

    milvus::EmbeddingList emb1;
    emb1.AddFloatVector({1.0f, 2.0f, 3.0f});
    req.AddEmbeddingList(std::move(emb1));

    milvus::EmbeddingList emb2;
    emb2.AddInt8Vector(std::vector<int8_t>{1, 2, 3});
    req.AddEmbeddingList(std::move(emb2));

    EXPECT_EQ(req.EmbeddingLists().size(), 2);
}

TEST_F(SearchRequestTest, SearchRequestBaseSetMethods) {
    milvus::SearchRequest req;

    // SetAnnsField
    req.SetAnnsField("vec_field");
    EXPECT_EQ(req.AnnsField(), "vec_field");

    // SetLimit
    req.SetLimit(50);
    EXPECT_EQ(req.Limit(), 50);

    // SetMetricType
    req.SetMetricType(milvus::MetricType::COSINE);
    EXPECT_EQ(req.MetricType(), milvus::MetricType::COSINE);

    // SetRadius / Radius
    req.SetRadius(1.5);
    EXPECT_DOUBLE_EQ(req.Radius(), 1.5);

    // SetRangeFilter / RangeFilter
    req.SetRangeFilter(0.5);
    EXPECT_DOUBLE_EQ(req.RangeFilter(), 0.5);

    // SetRange (sets both)
    req.SetRange(0.3, 1.0);
    EXPECT_DOUBLE_EQ(req.RangeFilter(), 0.3);
    EXPECT_DOUBLE_EQ(req.Radius(), 1.0);

    // SetTimezone / Timezone
    req.SetTimezone("UTC+8");
    EXPECT_EQ(req.Timezone(), "UTC+8");

    // SetTimeFields / TimeFields
    EXPECT_TRUE(req.TimeFields().empty());
    req.WithTimeFields("year, month, day");
    EXPECT_EQ(req.TimeFields(), "year, month, day");
    EXPECT_EQ(req.ExtraParams().at("time_fields"), "year, month, day");
    req.SetTimeFields("year,month");
    EXPECT_EQ(req.TimeFields(), "year,month");
    req.SetTimeFields("");
    EXPECT_TRUE(req.TimeFields().empty());
    EXPECT_TRUE(req.ExtraParams().find("time_fields") == req.ExtraParams().end());

    // Filter / SetFilter (via SearchRequestBase through SearchRequest)
    req.WithFilter("age > 10");
    EXPECT_EQ(req.Filter(), "age > 10");

    // SetFilterTemplates
    std::unordered_map<std::string, nlohmann::json> tmpls;
    tmpls["threshold"] = 100;
    req.WithFilterTemplates(std::move(tmpls));
    EXPECT_EQ(req.FilterTemplates().size(), 1);

    // SetFilterTemplates
    std::unordered_map<std::string, nlohmann::json> tmpls2;
    tmpls2["age"] = 20;
    req.SetFilterTemplates(std::move(tmpls2));
    ASSERT_EQ(req.FilterTemplates().size(), 1);
    EXPECT_EQ(req.FilterTemplates().at("age"), 20);

    // Validate
    req.AddFloatVector({1.0f, 2.0f, 3.0f});
    auto status = req.Validate();
    EXPECT_TRUE(status.IsOk());
}

class HybridSearchRequestTest : public ::testing::Test {};

TEST_F(HybridSearchRequestTest, GettersAndSetters) {
    milvus::HybridSearchRequest req;

    req.WithCollectionName("hybrid_coll");
    EXPECT_EQ(req.CollectionName(), "hybrid_coll");

    // AddSubRequest
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec1").WithLimit(10);
    req.AddSubRequest(sub);
    EXPECT_EQ(req.SubRequests().size(), 1);

    // Rerank
    auto rerank = std::make_shared<milvus::RRFRerank>(60);
    req.WithRerank(rerank);
    EXPECT_NE(req.Rerank(), nullptr);

    // Limit
    req.WithLimit(20);
    EXPECT_EQ(req.Limit(), 20);

    // Offset
    req.WithOffset(10);
    EXPECT_EQ(req.Offset(), 10);

    // GroupByField
    req.WithGroupByField("category");
    EXPECT_EQ(req.GetGroupByField(), "category");

    // GroupSize
    req.WithGroupSize(5);
    EXPECT_EQ(req.GroupSize(), 5);

    // AddOutputField (inherited from DQLRequestBase)
    req.AddOutputField("field1");
    EXPECT_EQ(req.OutputFields().size(), 1);

    // AddExtraParam
    req.AddExtraParam("hints", "segcore");
    EXPECT_EQ(req.ExtraParams().at("hints"), "segcore");

    // TimeFields
    EXPECT_TRUE(req.TimeFields().empty());
    req.WithTimeFields("year, month, day");
    EXPECT_EQ(req.TimeFields(), "year, month, day");
    EXPECT_EQ(req.ExtraParams().at("time_fields"), "year, month, day");
    req.SetTimeFields("year,month");
    EXPECT_EQ(req.TimeFields(), "year,month");
    req.SetTimeFields("");
    EXPECT_TRUE(req.TimeFields().empty());
    EXPECT_TRUE(req.ExtraParams().find("time_fields") == req.ExtraParams().end());

    // ConsistencyLevel (inherited from DQLRequestBase)
    req.WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::STRONG);

    // Plain setters
    std::vector<milvus::SubSearchRequestPtr> subs{std::make_shared<milvus::SubSearchRequest>()};
    req.SetSubRequests(std::move(subs));
    EXPECT_EQ(req.SubRequests().size(), 1);
    req.SetRerank(std::make_shared<milvus::WeightedRerank>(std::vector<float>{0.5f, 0.5f}));
    EXPECT_NE(req.Rerank(), nullptr);
    req.SetOffset(5);
    EXPECT_EQ(req.Offset(), 5);
    req.SetRoundDecimal(2);
    EXPECT_EQ(req.GetRoundDecimal(), 2);
    req.SetIgnoreGrowing(false);
    EXPECT_FALSE(req.IgnoreGrowing());
    req.SetGroupSize(6);
    EXPECT_EQ(req.GroupSize(), 6);
    req.SetStrictGroupSize(false);
    EXPECT_FALSE(req.StrictGroupSize());
}

TEST_F(HybridSearchRequestTest, FunctionChainsGettersAndSetters) {
    milvus::HybridSearchRequest req;

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(5);
    req.AddFunctionChain(chain);
    ASSERT_EQ(req.FunctionChains().size(), 1);
    EXPECT_EQ(req.FunctionChains().at(0).Name(), "chain");
    EXPECT_EQ(req.FunctionChains().at(0).Stage(), milvus::FunctionChainStage::L2_RERANK);

    milvus::FunctionChain chain2(milvus::FunctionChainStage::L2_RERANK, "chain2");
    std::vector<milvus::FunctionChain> chains{chain2};
    auto& ref = req.WithFunctionChains(std::move(chains));
    EXPECT_EQ(&ref, &req);
    ASSERT_EQ(req.FunctionChains().size(), 1);
    EXPECT_EQ(req.FunctionChains().at(0).Name(), "chain2");

    milvus::FunctionChain chain3(milvus::FunctionChainStage::L2_RERANK, "chain3");
    std::vector<milvus::FunctionChain> chains2{chain3};
    req.SetFunctionChains(std::move(chains2));
    ASSERT_EQ(req.FunctionChains().size(), 1);
    EXPECT_EQ(req.FunctionChains().at(0).Name(), "chain3");
}

TEST_F(HybridSearchRequestTest, WithRoundDecimal) {
    milvus::HybridSearchRequest req;
    auto& ref = req.WithRoundDecimal(4);
    EXPECT_EQ(req.GetRoundDecimal(), 4);
    EXPECT_EQ(&ref, &req);
}

TEST_F(HybridSearchRequestTest, WithStrictGroupSize) {
    milvus::HybridSearchRequest req;
    EXPECT_FALSE(req.StrictGroupSize());

    auto& ref = req.WithStrictGroupSize(true);
    EXPECT_TRUE(req.StrictGroupSize());
    EXPECT_EQ(&ref, &req);
}

class QueryIteratorRequestTest : public ::testing::Test {};

TEST_F(QueryIteratorRequestTest, SetReduceStopForBest) {
    milvus::QueryIteratorRequest req;
    EXPECT_TRUE(req.ReduceStopForBest());

    req.SetReduceStopForBest(false);
    EXPECT_FALSE(req.ReduceStopForBest());

    auto& ref = req.WithReduceStopForBest(true);
    EXPECT_TRUE(req.ReduceStopForBest());
    EXPECT_EQ(&ref, &req);
}

TEST_F(QueryIteratorRequestTest, SetCursor) {
    milvus::QueryIteratorRequest req;
    EXPECT_EQ(req.Cursor(), nullptr);

    milvus::QueryIteratorCursor cursor;
    cursor.WithSessionTs(12345).WithIntPk(7).WithLastElementOffset(3);
    req.SetCursor(cursor);
    ASSERT_NE(req.Cursor(), nullptr);
    EXPECT_EQ(req.Cursor()->SessionTs(), 12345);
    EXPECT_EQ(req.Cursor()->IntPk(), 7);
    EXPECT_EQ(req.Cursor()->LastElementOffset(), 3);

    auto& ref = req.WithCursor(cursor);
    EXPECT_EQ(&ref, &req);
    ASSERT_NE(req.Cursor(), nullptr);
    EXPECT_EQ(req.Cursor()->IntPk(), 7);
}

TEST_F(SearchRequestTest, ValidateRejectsInvalidRoundDecimal) {
    milvus::SearchRequest req;
    req.WithLimit(10).WithRoundDecimal(7);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(SearchRequestTest, ValidateHandlesNonNumericRoundDecimalWithoutThrowing) {
    milvus::SearchRequest req;
    req.WithLimit(10);
    req.AddExtraParam("round_decimal", "not-a-number");

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateRejectsNonPositiveLimit) {
    milvus::HybridSearchRequest req;
    req.WithLimit(0);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateRejectsInvalidRoundDecimal) {
    milvus::HybridSearchRequest req;
    req.WithLimit(10).WithRoundDecimal(7);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateHandlesNonNumericRoundDecimalWithoutThrowing) {
    milvus::HybridSearchRequest req;
    req.WithLimit(10);
    req.AddExtraParam("round_decimal", "not-a-number");

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateAcceptsFullyValidRequest) {
    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);
    req.WithRerank(std::make_shared<milvus::RRFRerank>(60));

    auto status = req.Validate();
    EXPECT_TRUE(status.IsOk());
}

TEST_F(HybridSearchRequestTest, ValidateAcceptsFunctionChains) {
    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(5);
    req.AddFunctionChain(chain);

    auto status = req.Validate();
    EXPECT_TRUE(status.IsOk());
}

TEST_F(HybridSearchRequestTest, ValidateRejectsFunctionChainsAndRerankTogether) {
    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);

    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(5);
    req.AddFunctionChain(chain);
    req.WithRerank(std::make_shared<milvus::RRFRerank>(60));

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateRejectsUndefinedRerankAndChains) {
    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateRejectsFunctionChainNonPositiveLimit) {
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(0, 0);

    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);
    req.AddFunctionChain(chain);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Function chain limit must be greater than 0");
}

TEST_F(HybridSearchRequestTest, ValidateRejectsFunctionChainNegativeOffset) {
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");
    chain.Limit(10, -1);

    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);
    req.AddFunctionChain(chain);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_EQ(status.Message(), "Function chain offset must be greater than or equal to 0");
}

TEST_F(HybridSearchRequestTest, ValidateRejectsNullSubRequest) {
    milvus::HybridSearchRequest req;
    req.WithLimit(10);
    req.AddSubRequest(nullptr);
    req.WithRerank(std::make_shared<milvus::RRFRerank>(60));

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateRejectsMissingRerank) {
    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(HybridSearchRequestTest, ValidateRejectsNonRerankFunction) {
    milvus::HybridSearchRequest req;
    auto sub = std::make_shared<milvus::SubSearchRequest>();
    sub->WithAnnsField("vec").WithLimit(10);
    sub->AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});
    req.WithLimit(10).AddSubRequest(sub);
    req.WithRerank(std::make_shared<milvus::Function>("not_rerank", milvus::FunctionType::UNKNOWN));

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(SearchRequestTest, BulkVectorSetters) {
    milvus::SearchRequest req;

    // WithBinaryVectors (string array, auto-converted)
    req.WithBinaryVectors(std::vector<std::string>{std::string("\xFF\x00", 2), std::string("\x01\x02", 2)});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);
    EXPECT_EQ(req.TargetVectors()->Type(), milvus::DataType::BINARY_VECTOR);

    // WithBinaryVectors (uint8 array)
    req.WithBinaryVectors(std::vector<milvus::BinaryVecFieldData::ElementT>{{0xFF, 0x00}, {0x01, 0x02}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithFloatVectors
    req.WithFloatVectors(std::vector<milvus::FloatVecFieldData::ElementT>{{1.0f, 2.0f}, {3.0f, 4.0f}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);
    EXPECT_EQ(req.TargetVectors()->Type(), milvus::DataType::FLOAT_VECTOR);

    // WithSparseVectors (map)
    std::vector<milvus::SparseFloatVecFieldData::ElementT> sparse{{{1, 0.1f}}, {{5, 0.2f}}};
    req.WithSparseVectors(std::move(sparse));
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithSparseVectors (json dict)
    req.WithSparseVectors(std::vector<nlohmann::json>{{{"1", 0.1}}, {{"5", 0.2}}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithFloat16Vectors (uint16 array)
    req.WithFloat16Vectors(std::vector<milvus::Float16VecFieldData::ElementT>{{0x3C00}, {0x4000}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithFloat16Vectors (float array, auto-convert)
    req.WithFloat16Vectors(std::vector<std::vector<float>>{{1.0f}, {2.0f}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithBFloat16Vectors (uint16 array)
    req.WithBFloat16Vectors(std::vector<milvus::BFloat16VecFieldData::ElementT>{{0x3F80}, {0x4000}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithBFloat16Vectors (float array, auto-convert)
    req.WithBFloat16Vectors(std::vector<std::vector<float>>{{1.0f}, {2.0f}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithInt8Vectors
    req.WithInt8Vectors(std::vector<milvus::Int8VecFieldData::ElementT>{{1, -2}, {3, -4}});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithEmbeddedTexts
    req.WithEmbeddedTexts(std::vector<std::string>{"hello", "world"});
    EXPECT_EQ(req.TargetVectors()->Count(), 2);

    // WithEmbeddingLists
    std::vector<milvus::EmbeddingList> emb_lists;
    milvus::EmbeddingList emb1;
    emb1.AddFloatVector({1.0f, 2.0f});
    emb_lists.emplace_back(std::move(emb1));
    auto& ref = req.WithEmbeddingLists(std::move(emb_lists));
    EXPECT_EQ(&ref, &req);
    ASSERT_EQ(req.EmbeddingLists().size(), 1);
}

TEST_F(SearchRequestTest, RlsContext) {
    milvus::SearchRequest req;

    EXPECT_TRUE(req.RLSPrincipal().empty());
    EXPECT_FALSE(req.SkipRLS());

    req.WithRLSPrincipal("alice").WithSkipRLS(true);
    EXPECT_EQ(req.RLSPrincipal(), "alice");
    EXPECT_TRUE(req.SkipRLS());

    req.SetRLSPrincipal("bob");
    req.SetSkipRLS(false);
    EXPECT_EQ(req.RLSPrincipal(), "bob");
    EXPECT_FALSE(req.SkipRLS());
}

TEST_F(SearchRequestTest, StageOnlyFunctionChainPassesValidate) {
    // pymilvus search_function_chains_schema accepts a stage-only chain; the
    // at-least-one-op rule applies to QUERY chains and hybrid sub-search chains only.
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");

    milvus::SearchRequest req;
    req.WithIDs({1, 2}).WithFunctionChains({chain});

    auto status = req.Validate();
    EXPECT_TRUE(status.IsOk()) << status.Message();
}

TEST_F(HybridSearchRequestTest, StageOnlyFunctionChainPassesValidate) {
    // pymilvus hybrid_function_chains_schema accepts a stage-only chain; the
    // at-least-one-op rule applies to QUERY chains and hybrid sub-search chains only.
    milvus::FunctionChain chain(milvus::FunctionChainStage::L2_RERANK, "chain");

    milvus::HybridSearchRequest req;
    req.WithCollectionName("coll").WithLimit(10).WithFunctionChains({chain});

    auto status = req.Validate();
    EXPECT_TRUE(status.IsOk()) << status.Message();
}

TEST_F(HybridSearchRequestTest, RlsContext) {
    milvus::HybridSearchRequest req;

    EXPECT_TRUE(req.RLSPrincipal().empty());
    EXPECT_FALSE(req.SkipRLS());

    req.WithRLSPrincipal("alice").WithSkipRLS(true);
    EXPECT_EQ(req.RLSPrincipal(), "alice");
    EXPECT_TRUE(req.SkipRLS());

    req.SetRLSPrincipal("bob");
    req.SetSkipRLS(false);
    EXPECT_EQ(req.RLSPrincipal(), "bob");
    EXPECT_FALSE(req.SkipRLS());
}

TEST_F(QueryIteratorRequestTest, RlsContext) {
    milvus::QueryIteratorRequest req;

    EXPECT_TRUE(req.RLSPrincipal().empty());
    EXPECT_FALSE(req.SkipRLS());

    req.WithRLSPrincipal("alice").WithSkipRLS(true);
    EXPECT_EQ(req.RLSPrincipal(), "alice");
    EXPECT_TRUE(req.SkipRLS());

    req.SetRLSPrincipal("bob");
    req.SetSkipRLS(false);
    EXPECT_EQ(req.RLSPrincipal(), "bob");
    EXPECT_FALSE(req.SkipRLS());
}

TEST_F(QueryRequestTest, FluentAddExtraParamRejectsAmbiguousKeys) {
    milvus::QueryRequest req;
    req.AddExtraParam("metric_type", "COSINE");
    req.AddExtraParam("topk", "5");
    EXPECT_TRUE(req.ExtraParams().empty());
}

TEST_F(HybridSearchRequestTest, FluentAddExtraParamRejectsAmbiguousKeys) {
    milvus::HybridSearchRequest req;
    req.AddExtraParam("metric_type", "COSINE");
    req.AddExtraParam("params", R"({"nprobe":"16"})");
    EXPECT_TRUE(req.ExtraParams().empty());
}

TEST_F(GetRequestTest, FluentAddExtraParamRejectsAmbiguousKeys) {
    milvus::GetRequest req;
    req.AddExtraParam("cluster_id", "cluster-a");
    EXPECT_TRUE(req.ExtraParams().empty());
}

class GrepRequestTest : public ::testing::Test {};

TEST_F(GrepRequestTest, GettersAndSetters) {
    milvus::GrepRequest req;
    EXPECT_TRUE(req.CollectionName().empty());
    EXPECT_TRUE(req.TextField().empty());
    EXPECT_TRUE(req.Args().empty());
    EXPECT_EQ(req.Limit(), 100);
    EXPECT_EQ(req.Offset(), 0);
    EXPECT_EQ(req.MatchField(), "matches");
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::NONE);

    req.WithCollectionName("books")
        .WithTextField("body")
        .WithArgs("-i -e 'milvus'")
        .WithFilter("id >= 3")
        .WithOutputFields({"id", "body"})
        .WithLimit(20)
        .WithOffset(5)
        .WithMatchField("matches")
        .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG);

    EXPECT_EQ(req.CollectionName(), "books");
    EXPECT_EQ(req.TextField(), "body");
    EXPECT_EQ(req.Args(), "-i -e 'milvus'");
    EXPECT_EQ(req.Filter(), "id >= 3");
    EXPECT_EQ(req.Limit(), 20);
    EXPECT_EQ(req.Offset(), 5);
    EXPECT_EQ(req.MatchField(), "matches");
    EXPECT_EQ(req.GetConsistencyLevel(), milvus::ConsistencyLevel::STRONG);
}

TEST_F(GrepRequestTest, ToQueryRequestForwardsAllFields) {
    milvus::GrepRequest req;
    req.WithDatabaseName("my_db")
        .WithCollectionName("books")
        .WithPartitionNames({"p1", "p2"})
        .WithTextField("body")
        .WithArgs("-i -e 'milvus'")
        .WithFilter("id >= 3")
        .WithFilterTemplates({{"age", 3}})
        .WithOutputFields({"id", "body"})
        .WithLimit(20)
        .WithOffset(5)
        .WithIgnoreGrowing(true)
        .WithTimezone("UTC")
        .WithConsistencyLevel(milvus::ConsistencyLevel::STRONG)
        .WithMatchField("matches")
        .WithRLSPrincipal("alice")
        .WithSkipRLS(true);

    auto query = req.ToQueryRequest();
    EXPECT_EQ(query.DatabaseName(), "my_db");
    EXPECT_EQ(query.CollectionName(), "books");
    EXPECT_EQ(query.PartitionNames(), (std::set<std::string>{"p1", "p2"}));
    EXPECT_EQ(query.Filter(), "id >= 3");
    ASSERT_EQ(query.FilterTemplates().size(), 1u);
    EXPECT_EQ(query.FilterTemplates().at("age"), 3);
    EXPECT_EQ(query.OutputFields(), (std::set<std::string>{"id", "body"}));
    EXPECT_EQ(query.Limit(), 20);
    EXPECT_EQ(query.Offset(), 5);
    EXPECT_TRUE(query.IgnoreGrowing());
    EXPECT_EQ(query.Timezone(), "UTC");
    EXPECT_EQ(query.GetConsistencyLevel(), milvus::ConsistencyLevel::STRONG);
    EXPECT_EQ(query.RLSPrincipal(), "alice");
    EXPECT_TRUE(query.SkipRLS());

    ASSERT_EQ(query.FunctionChains().size(), 1u);
    const auto& chain = query.FunctionChains()[0];
    EXPECT_EQ(chain.Stage(), milvus::FunctionChainStage::QUERY_SCAN);
    EXPECT_EQ(chain.Name(), "grep");
    ASSERT_EQ(chain.Ops().size(), 1u);
    EXPECT_EQ(chain.Ops()[0].Op(), "grep");
    ASSERT_EQ(chain.Ops()[0].Inputs().size(), 1u);
    EXPECT_EQ(chain.Ops()[0].Inputs()[0], "body");
    ASSERT_EQ(chain.Ops()[0].Outputs().size(), 1u);
    EXPECT_EQ(chain.Ops()[0].Outputs()[0], "matches");
    EXPECT_EQ(chain.OutputColumns().size(), 1u);
    EXPECT_EQ(chain.OutputColumns()[0], "matches");
}

TEST_F(GrepRequestTest, ToQueryRequestBuildsQueryScanChain) {
    milvus::GrepRequest req;
    req.WithCollectionName("books")
        .WithTextField("body")
        .WithArgs("-i -e 'milvus'")
        .WithOutputFields({"id", "body"})
        .WithLimit(10);

    auto query = req.ToQueryRequest();
    EXPECT_EQ(query.CollectionName(), "books");
    ASSERT_EQ(query.FunctionChains().size(), 1u);
    const auto& chain = query.FunctionChains()[0];
    EXPECT_EQ(chain.Stage(), milvus::FunctionChainStage::QUERY_SCAN);
    EXPECT_EQ(chain.Name(), "grep");
    ASSERT_EQ(chain.Ops().size(), 1u);
    EXPECT_EQ(chain.Ops()[0].Op(), "grep");
    ASSERT_EQ(chain.Ops()[0].Inputs().size(), 1u);
    EXPECT_EQ(chain.Ops()[0].Inputs()[0], "body");
    ASSERT_EQ(chain.Ops()[0].Outputs().size(), 1u);
    EXPECT_EQ(chain.Ops()[0].Outputs()[0], "matches");
    EXPECT_EQ(chain.OutputColumns().size(), 1u);
    EXPECT_EQ(chain.OutputColumns()[0], "matches");
    EXPECT_EQ(query.Limit(), 10);
}

TEST_F(GrepRequestTest, ValidateRejectsEmptyRequiredFields) {
    milvus::GrepRequest req;
    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());

    req.WithCollectionName("books");
    status = req.Validate();
    EXPECT_FALSE(status.IsOk());

    req.WithTextField("body");
    status = req.Validate();
    EXPECT_FALSE(status.IsOk());

    req.WithArgs("-i -e 'x'");
    status = req.Validate();
    EXPECT_TRUE(status.IsOk());
}

TEST_F(GrepRequestTest, ValidateRejectsBlankAndReservedFields) {
    milvus::GrepRequest req;
    req.WithCollectionName("books").WithArgs("-i -e 'x'");

    req.WithTextField("   ");
    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_NE(status.Message().find("text_field cannot be empty"), std::string::npos);

    req.WithTextField("body").WithMatchField("   ");
    status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_NE(status.Message().find("match_field cannot be empty"), std::string::npos);

    req.WithMatchField("_original_idx");
    status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_NE(status.Message().find("reserved name: _original_idx"), std::string::npos);
}

class ExecuteDqlRequestTest : public ::testing::Test {};

TEST_F(ExecuteDqlRequestTest, GettersAndSetters) {
    milvus::ExecuteDqlRequest req;
    EXPECT_TRUE(req.Requests().empty());
    EXPECT_EQ(req.MaxConcurrency(), 0);
    EXPECT_FALSE(req.HasTimeoutMs());
    EXPECT_EQ(req.TimeoutMs(), 0);

    milvus::SearchRequest search;
    search.WithCollectionName("foo").WithLimit(1).WithFilter("id > 0");
    req.WithMaxConcurrency(4).WithTimeoutMs(2000).AddRequest(search);

    EXPECT_EQ(req.MaxConcurrency(), 4);
    EXPECT_TRUE(req.HasTimeoutMs());
    EXPECT_EQ(req.TimeoutMs(), 2000);
    ASSERT_EQ(req.Requests().size(), 1u);
    EXPECT_EQ(req.Requests()[0].CollectionName(), "foo");

    milvus::ExecuteDqlRequest req2;
    req2.WithRequests({search, search});
    ASSERT_EQ(req2.Requests().size(), 2u);
}

TEST_F(ExecuteDqlRequestTest, ValidateRejectsEmptyBatch) {
    milvus::ExecuteDqlRequest req;
    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(ExecuteDqlRequestTest, ValidateRejectsNegativeTimeout) {
    milvus::ExecuteDqlRequest req;
    req.WithTimeoutMs(-1);
    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
}

TEST_F(ExecuteDqlRequestTest, ValidatePrefixesItemIndexOnFailure) {
    milvus::SearchRequest valid;
    valid.WithCollectionName("foo").WithAnnsField("anns_dummy").WithFilter("id > 0").WithLimit(1);
    valid.AddFloatVector(std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f});

    milvus::SearchRequest invalid;
    invalid.WithCollectionName("foo");  // no target vector assigned

    milvus::ExecuteDqlRequest req;
    req.AddRequest(valid);
    req.AddRequest(invalid);

    auto status = req.Validate();
    EXPECT_FALSE(status.IsOk());
    EXPECT_EQ(status.Code(), milvus::StatusCode::INVALID_ARGUMENT);
    EXPECT_NE(status.Message().find("item 1:"), std::string::npos);
}
