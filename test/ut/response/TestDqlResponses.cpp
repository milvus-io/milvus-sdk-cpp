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

class QueryResponseTest : public ::testing::Test {};

TEST_F(QueryResponseTest, SetterAndGetter) {
    milvus::QueryResponse resp;
    milvus::QueryResults results;
    resp.SetResults(std::move(results));
    (void)resp.Results();

    EXPECT_EQ(resp.SessionTs(), 0u);
    EXPECT_EQ(resp.Cost(), -1);
    EXPECT_EQ(resp.ScannedRemoteBytes(), -1);
    EXPECT_EQ(resp.ScannedTotalBytes(), -1);
    EXPECT_FLOAT_EQ(resp.CacheHitRatio(), -1.0f);

    resp.SetSessionTs(100);
    resp.SetCost(101);
    resp.SetScannedRemoteBytes(102);
    resp.SetScannedTotalBytes(103);
    resp.SetCacheHitRatio(0.5f);

    EXPECT_EQ(resp.SessionTs(), 100u);
    EXPECT_EQ(resp.Cost(), 101);
    EXPECT_EQ(resp.ScannedRemoteBytes(), 102);
    EXPECT_EQ(resp.ScannedTotalBytes(), 103);
    EXPECT_FLOAT_EQ(resp.CacheHitRatio(), 0.5f);
}

class SearchResponseTest : public ::testing::Test {};

TEST_F(SearchResponseTest, SetterAndGetter) {
    milvus::SearchResponse resp;
    milvus::SearchResults results;
    resp.SetResults(std::move(results));
    (void)resp.Results();

    EXPECT_EQ(resp.SessionTs(), 0u);
    EXPECT_EQ(resp.Cost(), -1);
    EXPECT_EQ(resp.ScannedRemoteBytes(), -1);
    EXPECT_EQ(resp.ScannedTotalBytes(), -1);
    EXPECT_FLOAT_EQ(resp.CacheHitRatio(), -1.0f);

    resp.SetSessionTs(100);
    resp.SetCost(101);
    resp.SetScannedRemoteBytes(102);
    resp.SetScannedTotalBytes(103);
    resp.SetCacheHitRatio(0.5f);

    EXPECT_EQ(resp.SessionTs(), 100u);
    EXPECT_EQ(resp.Cost(), 101);
    EXPECT_EQ(resp.ScannedRemoteBytes(), 102);
    EXPECT_EQ(resp.ScannedTotalBytes(), 103);
    EXPECT_FLOAT_EQ(resp.CacheHitRatio(), 0.5f);

    milvus::AggregationBucket bucket;
    bucket.count = 7;
    bucket.key.push_back({101, "category", "books"});
    milvus::AggregationBuckets aggregation_buckets{{bucket}};
    resp.SetAggregationBuckets(std::move(aggregation_buckets));
    ASSERT_EQ(resp.AggregationBuckets().size(), 1);
    ASSERT_EQ(resp.AggregationBuckets().at(0).size(), 1);
    EXPECT_EQ(resp.AggregationBuckets().at(0).at(0).count, 7);
}

class ExecuteDqlResponseTest : public ::testing::Test {};

TEST_F(ExecuteDqlResponseTest, DqlResultSetterAndGetter) {
    milvus::DqlResult item;
    EXPECT_FALSE(item.Ok());
    EXPECT_FALSE(item.HasSearch());
    EXPECT_FALSE(item.HasAggregationBuckets());

    milvus::SearchResults results;
    item.SetSearch(std::move(results));
    EXPECT_TRUE(item.HasSearch());
    EXPECT_TRUE(item.Ok());

    milvus::AggregationBucket bucket;
    bucket.count = 3;
    bucket.key.push_back({1, "tag", "a"});
    milvus::AggregationBuckets aggregation_buckets{{bucket}};
    item.SetAggregationBuckets(std::move(aggregation_buckets));
    EXPECT_TRUE(item.HasAggregationBuckets());
    ASSERT_EQ(item.AggregationBuckets().size(), 1);
    ASSERT_EQ(item.AggregationBuckets().at(0).size(), 1);
    EXPECT_EQ(item.AggregationBuckets().at(0).at(0).count, 3);

    milvus::Status failed{milvus::StatusCode::SERVER_FAILED, "boom", 0, 1100, 1100};
    item.SetStatus(failed);
    EXPECT_FALSE(item.Ok());
    EXPECT_EQ(item.GetStatus().ServerCode(), 1100);
}
