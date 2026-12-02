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

#include <memory>
#include <set>
#include <string>
#include <unordered_map>

#include "../Status.h"
#include "Constants.h"
#include "EmbeddingList.h"
#include "MetricType.h"
#include "milvus/Export.h"

namespace milvus {

/**
 * @brief Base class holding the extra-parameters key/value map shared by DQL requests.
 *
 * ExtraParams() exposes the map read-only; AddExtraParam() validates the key against
 * IsAmbiguousParam() (defined in the implementation layer) and writes into the
 * protected map. Derived classes keep their historical AddExtraParam() overload
 * (Status for legacy arguments, the concrete request reference for V2 requests); the
 * V2 fluent overloads delegate to this implementation.
 */
class MILVUS_SDK_API ExtraParamsRequestBase {
 public:
    /**
     * @brief Get the extra parameters.
     * @return the extra params.
     */
    const std::unordered_map<std::string, std::string>&
    ExtraParams() const;

    /**
     * @brief Add an extra parameter.
     * @param [in] key the key.
     * @param [in] value the value.
     */
    Status
    AddExtraParam(const std::string& key, const std::string& value);

 protected:
    /**
     * @brief Constructor
     */
    ExtraParamsRequestBase() = default;

    std::unordered_map<std::string, std::string> extra_params_;
};

/**
 * @brief A base class for SubSearchRequest and SearchArguments
 */
class MILVUS_SDK_API SearchRequestBase : public ExtraParamsRequestBase {
 protected:
    /**
     * @brief Constructor
     */
    SearchRequestBase() = default;
    virtual ~SearchRequestBase() = default;

 public:
    /**
     * @brief Get filter expression.
     * @return the filter.
     */
    const std::string&
    Filter() const;

    /**
     * @brief Set filter expression.
     * @param [in] filter the filter.
     */
    Status
    SetFilter(std::string filter);

    /**
     * @brief Add a filter template.
     * Expression template, to improve expression parsing performance in complicated list.
     * Assume user has a filter = "pk > 3 and city in ["beijing", "shanghai", ......]
     * The long list of city will increase the time cost to parse this expression.
     * So, we provide filterTemplate for this purpose, user can set filter like this:
     *     filter = "pk > {age} and city in {city}"
     *     filterTemplate = {"age": 3, "city": ["beijing", "shanghai", ......]}
     * Valid value of a template can be:
     *     boolean, numeric, string, array.
     * @param [in] key the key.
     * @param [in] filter_template the filter template.
     */
    Status
    AddFilterTemplate(std::string key, const nlohmann::json& filter_template);

    /**
     * @brief Get filter templates.
     * @return the filter templates.
     */
    const std::unordered_map<std::string, nlohmann::json>&
    FilterTemplates() const;

    /**
     * @brief Set filter templates.
     * @param [in] filter_templates the filter templates.
     */
    Status
    SetFilterTemplates(std::unordered_map<std::string, nlohmann::json>&& filter_templates);

    /**
     * @brief Get target vectors.
     * @return the target vectors.
     */
    FieldDataPtr
    TargetVectors() const;

    /**
     * @brief Get embedding lists for struct field ann search.
     * @return the embedding lists.
     */
    const std::vector<EmbeddingList>&
    EmbeddingLists() const;

    /**
     * @brief Add a binary vector to search.
     */
    Status
    AddBinaryVector(const std::string& vector);

    /**
     * @brief Add a binary vector to search.
     */
    Status
    AddBinaryVector(const BinaryVecFieldData::ElementT& vector);

    /**
     * @brief Add a float vector to search.
     */
    Status
    AddFloatVector(const FloatVecFieldData::ElementT& vector);

    /**
     * @brief Add a sparse vector to search.
     */
    Status
    AddSparseVector(const SparseFloatVecFieldData::ElementT& vector);

    /**
     * @brief Add a sparse vector to search.
     * We support two patterns of sparse vector:
     *  1. a json dict like {"1": 0.1, "5": 0.2, "8": 0.15}.
     *  2. a json dict like {"indices": [1, 5, 8], "values": [0.1, 0.2, 0.15]}.
     */
    Status
    AddSparseVector(const nlohmann::json& vector);

    /**
     * @brief Add a float16 vector to search.
     */
    Status
    AddFloat16Vector(const Float16VecFieldData::ElementT& vector);

    /**
     * @brief Add a float16 vector to search.
     * This method automatically converts the float array to float16 binary.
     */
    Status
    AddFloat16Vector(const std::vector<float>& vector);

    /**
     * @brief Add a bfloat16 vector to search.
     */
    Status
    AddBFloat16Vector(const BFloat16VecFieldData::ElementT& vector);

    /**
     * @brief Add a bfloat16 vector to search.
     * This method automatically converts the float array to bfloat16 binary.
     */
    Status
    AddBFloat16Vector(const std::vector<float>& vector);

    /**
     * @brief Add a text to search. Only works for BM25 function.
     * @param [in] text the text.
     */
    Status
    AddEmbeddedText(const std::string& text);

    /**
     * @brief Add an int8 vector to search.
     */
    Status
    AddInt8Vector(const Int8VecFieldData::ElementT& vector);

    /**
     * @brief Add an embedding list to search on struct field.
     * @param [in] emb_list the emb list.
     */
    Status
    AddEmbeddingList(EmbeddingList&& emb_list);

    /**
     * @brief Get anns field name.
     * @return the anns field.
     */
    std::string
    AnnsField() const;

    /**
     * @brief Set target field of ann search.
     * @param [in] ann_field the ANN field.
     */
    Status
    SetAnnsField(const std::string& ann_field);

    /**
     * @brief Get search limit(topk).
     * @return the limit.
     */
    int64_t
    Limit() const;

    /**
     * @brief Set search limit(topk).
     * @param [in] limit the limit.
     */
    Status
    SetLimit(int64_t limit);

    /**
     * @brief Get the metric type.
     * @return the metric type.
     */
    ::milvus::MetricType
    MetricType() const;

    /**
     * @brief Specifies the metric type.
     * @param [in] metric_type the metric type.
     */
    Status
    SetMetricType(::milvus::MetricType metric_type);

    /**
     * @brief Get range radius.
     * @return
     */
    double
    Radius() const;

    /**
     * @brief Set range radius.
     * Note: this value is stored in the ExtraParams.
     * @return
     * @param [in] value the value.
     */
    Status
    SetRadius(double value);

    /**
     * @brief Get range filter.
     * @return
     */
    double
    RangeFilter() const;

    /**
     * @brief Set range filter.
     * Note: this value is stored in the ExtraParams.
     * @return
     * @param [in] value the value.
     */
    Status
    SetRangeFilter(double value);

    /**
     * @brief Set range radius.
     * @param range_filter while radius sets the outer limit of the search, range_filter can be optionally used to
     * define an inner boundary, creating a distance range within which vectors must fall to be considered matches.
     * @param radius defines the outer boundary of your search space. Only vectors that are within this distance from
     * the query vector are considered potential matches.
     */
    Status
    SetRange(double range_filter, double radius);

    /**
     * @brief Get timezone, takes effect for Timestamptz field.
     * Note: this value is stored in the ExtraParams.
     * @return the timezone.
     */
    std::string
    Timezone() const;

    /**
     * @brief Set timezone, takes effect for Timestamptz field.
     * Note: this value is stored in the ExtraParams.
     * @param [in] timezone the timezone.
     */
    Status
    SetTimezone(const std::string& timezone);

    /**
     * @brief Validate the search arguments and get the name of the target ANN field.
     * Note: in v2.4+, a collection can have one or more vector fields. If a collection has
     * only one vector field, users can leave the vector field name empty when adding target vectors,
     * the server can know the vector field name.
     * But if the collection has multiple vector fields, users need to provide a non-empty name
     * when adding a target vector. If target vectors are added multiple times, the caller must ensure that the field
     * name is the same; otherwise, Validate() returns an error.
     * The Validate() method is called before Search().
     * @return the validate.
     */
    Status
    Validate() const;

    ///////////////////////////////////////////////////////////////////////////////////////
    // deprecated methods
    /**
     * @brief Add a binary vector to search.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddBinaryVector(std::string field_name, const std::string& vector);

    /**
     * @brief Add a binary vector to search.
     * @deprecated replaced by same name method without field_name parameter
     * @param [in] field_name the field name.
     */
    Status
    AddBinaryVector(std::string field_name, const BinaryVecFieldData::ElementT& vector);

    /**
     * @brief Add a float vector to search.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddFloatVector(std::string field_name, const FloatVecFieldData::ElementT& vector);

    /**
     * @brief Add a sparse vector to search.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddSparseVector(std::string field_name, const SparseFloatVecFieldData::ElementT& vector);

    /**
     * @brief Add a sparse vector to search.
     * We support two patterns of sparse vector:
     *  1. a json dict like {"1": 0.1, "5": 0.2, "8": 0.15}.
     *  2. a json dict like {"indices": [1, 5, 8], "values": [0.1, 0.2, 0.15]}.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddSparseVector(std::string field_name, const nlohmann::json& vector);

    /**
     * @brief Add a float16 vector to search.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddFloat16Vector(std::string field_name, const Float16VecFieldData::ElementT& vector);

    /**
     * @brief Add a float16 vector to search.
     * This method automatically converts the float array to float16 binary.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddFloat16Vector(std::string field_name, const std::vector<float>& vector);

    /**
     * @brief Add a bfloat16 vector to search.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddBFloat16Vector(std::string field_name, const BFloat16VecFieldData::ElementT& vector);

    /**
     * @brief Add a bfloat16 vector to search.
     * This method automatically converts the float array to bfloat16 binary.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddBFloat16Vector(std::string field_name, const std::vector<float>& vector);

    /**
     * @brief Add a text to search. Only works for BM25 function.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     * @param [in] text the text.
     */
    Status
    AddEmbeddedText(std::string field_name, const std::string& text);

    /**
     * @brief Add an int8 vector to search.
     * @deprecated Replaced by the same method without the field_name parameter. Use SetAnnsField() to set the ANN
     * field name.
     * @param [in] field_name the field name.
     */
    Status
    AddInt8Vector(std::string field_name, const Int8VecFieldData::ElementT& vector);

 protected:
    std::string ann_field_;
    EmbeddingList target_vectors_;
    std::vector<EmbeddingList> embedding_lists_;  // for struct field ann search

    int64_t limit_{10};
    std::string filter_expression_;
    std::unordered_map<std::string, nlohmann::json> filter_templates_;

    ::milvus::MetricType metric_type_{::milvus::MetricType::DEFAULT};
};

/**
 * @brief Recurring template pattern class for SubSearchRequest and SearchRequest
 */
template <typename T>
/**
 * @brief CRTP helper that exposes vector-assignment setters on a search request type.
 *
 * Derived search request classes (for example SearchRequest, HybridSearchRequest and SubSearchRequest)
 * inherit the single-vector and multi-vector assignment methods declared here.
 */
class SearchRequestVectorAssigner : public SearchRequestBase {
 protected:
    /**
     * @brief Constructor
     */
    SearchRequestVectorAssigner() = default;

 public:
    ////////////////////////////////////////////////////////////////////////
    // single vector assigner
    /**
     * @brief Add a binary vector to search request.
     * This method automatically converts the string array to uint8 array.
     */
    T&
    AddBinaryVector(const std::string& vector) {
        SearchRequestBase::AddBinaryVector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a binary vector to search request.
     */
    T&
    AddBinaryVector(const BinaryVecFieldData::ElementT& vector) {
        SearchRequestBase::AddBinaryVector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a float vector to search request.
     */
    T&
    AddFloatVector(const FloatVecFieldData::ElementT& vector) {
        SearchRequestBase::AddFloatVector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a sparse vector to search request.
     */
    T&
    AddSparseVector(const SparseFloatVecFieldData::ElementT& vector) {
        SearchRequestBase::AddSparseVector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a sparse vector to search request.
     * We support two patterns of sparse vector:
     *  1. a json dict like {"1": 0.1, "5": 0.2, "8": 0.15}.
     *  2. a json dict like {"indices": [1, 5, 8], "values": [0.1, 0.2, 0.15]}.
     */
    T&
    AddSparseVector(const nlohmann::json& vector) {
        SearchRequestBase::AddSparseVector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a float16 vector to search request.
     */
    T&
    AddFloat16Vector(const Float16VecFieldData::ElementT& vector) {
        SearchRequestBase::AddFloat16Vector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a float16 vector to search request.
     * This method automatically converts the float array to float16 binary.
     */
    T&
    AddFloat16Vector(const std::vector<float>& vector) {
        SearchRequestBase::AddFloat16Vector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a bfloat16 vector to search request.
     */
    T&
    AddBFloat16Vector(const BFloat16VecFieldData::ElementT& vector) {
        SearchRequestBase::AddBFloat16Vector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a bfloat16 vector to search request.
     * This method automatically converts the float array to bfloat16 binary.
     */
    T&
    AddBFloat16Vector(const std::vector<float>& vector) {
        SearchRequestBase::AddBFloat16Vector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add a text to search request. Only works for BM25 function.
     * @param [in] text the text.
     */
    T&
    AddEmbeddedText(const std::string& text) {
        SearchRequestBase::AddEmbeddedText(text);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add an int8 vector to search request.
     */
    T&
    AddInt8Vector(const Int8VecFieldData::ElementT& vector) {
        SearchRequestBase::AddInt8Vector(vector);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Add an embedding list to search request on struct field.
     * @param [in] emb_list the emb list.
     */
    T&
    AddEmbeddingList(EmbeddingList&& emb_list) {
        SearchRequestBase::AddEmbeddingList(std::move(emb_list));
        return static_cast<T&>(*this);
    }

    ////////////////////////////////////////////////////////////////////////
    // multi vectors assigner
    /**
     * @brief Assign binary vectors to search request.
     * This method automatically converts the string array to uint8 array.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithBinaryVectors(const std::vector<std::string>& vectors) {
        target_vectors_.SetBinaryVectors(vectors);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign binary vectors to search request.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithBinaryVectors(std::vector<BinaryVecFieldData::ElementT>&& vectors) {
        target_vectors_.SetBinaryVectors(std::move(vectors));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign float vectors to search request.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithFloatVectors(std::vector<FloatVecFieldData::ElementT>&& vectors) {
        target_vectors_.SetFloatVectors(std::move(vectors));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign sparse vectors to search request.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithSparseVectors(std::vector<SparseFloatVecFieldData::ElementT>&& vectors) {
        target_vectors_.SetSparseVectors(std::move(vectors));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign sparse vectors to search request.
     * Note: this method will reset the vector list of the request.
     * We support two patterns of sparse vector:
     *  1. a json dict like {"1": 0.1, "5": 0.2, "8": 0.15}.
     *  2. a json dict like {"indices": [1, 5, 8], "values": [0.1, 0.2, 0.15]}.
     * @param [in] vectors the vectors.
     */
    T&
    WithSparseVectors(const std::vector<nlohmann::json>& vectors) {
        target_vectors_.SetSparseVectors(vectors);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign float16 vectors to search request.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithFloat16Vectors(std::vector<Float16VecFieldData::ElementT>&& vectors) {
        target_vectors_.SetFloat16Vectors(std::move(vectors));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign float16 vectors to search request.
     * This method automatically converts the float array to float16 binary.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithFloat16Vectors(const std::vector<std::vector<float>>& vectors) {
        target_vectors_.SetFloat16Vectors(vectors);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign bfloat16 vectors to search request.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithBFloat16Vectors(std::vector<BFloat16VecFieldData::ElementT>&& vectors) {
        target_vectors_.SetBFloat16Vectors(std::move(vectors));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign bfloat16 vectors to search request.
     * This method automatically converts the float array to bfloat16 binary.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithBFloat16Vectors(const std::vector<std::vector<float>>& vectors) {
        target_vectors_.SetBFloat16Vectors(vectors);
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign texts to search request. Only works for BM25 function.
     * Note: this method will reset the vector list of the request.
     * @param [in] texts the texts.
     */
    T&
    WithEmbeddedTexts(std::vector<std::string>&& texts) {
        target_vectors_.SetEmbeddedTexts(std::move(texts));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign int8 vectors to search request.
     * Note: this method will reset the vector list of the request.
     * @param [in] vectors the vectors.
     */
    T&
    WithInt8Vectors(std::vector<Int8VecFieldData::ElementT>&& vectors) {
        target_vectors_.SetInt8Vectors(std::move(vectors));
        return static_cast<T&>(*this);
    }

    /**
     * @brief Assign embedding lists to search request on struct field.
     * Note: this method will reset the vector list of the request.
     * @param [in] emb_lists the emb lists.
     */
    T&
    WithEmbeddingLists(std::vector<EmbeddingList>&& emb_lists) {
        embedding_lists_ = std::move(emb_lists);
        return static_cast<T&>(*this);
    }
};

}  // namespace milvus
