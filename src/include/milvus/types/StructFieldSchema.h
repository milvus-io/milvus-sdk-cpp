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

#include <map>
#include <vector>

#include "FieldSchema.h"
#include "milvus/Export.h"

namespace milvus {

/**
 * @brief Struct field (array of structs) schema used by CollectionSchema.
 *
 * A StructArray field stores an array of structured objects; its subfields are declared via
 * AddField() and its capacity is bounded by MaxCapacity.
 */
class MILVUS_SDK_API StructFieldSchema {
 public:
    /**
     * @brief Constructor
     */
    StructFieldSchema();

    /**
     * @brief Constructor
     * @param [in] name the name.
     * @param [in] description the description.
     */
    explicit StructFieldSchema(std::string name, std::string description = "");

    /**
     * @brief Name of this field, cannot be empty.
     * @return the name.
     */
    const std::string&
    Name() const;

    /**
     * @brief Set name of the field.
     * @param [in] name the name.
     */
    void
    SetName(std::string name);

    /**
     * @brief Set name of the field.
     * @param [in] name the name.
     */
    StructFieldSchema&
    WithName(std::string name);

    /**
     * @brief Description of this field, can be empty.
     * @return the description.
     */
    const std::string&
    Description() const;

    /**
     * @brief Set description of the field.
     * @param [in] description the description.
     */
    void
    SetDescription(std::string description);

    /**
     * @brief Set description of the field.
     * @param [in] description the description.
     */
    StructFieldSchema&
    WithDescription(std::string description);

    /**
     * @brief Get max capacity for the struct field
     * @return the max capacity.
     */
    int64_t
    MaxCapacity() const;

    /**
     * @brief Set max capacity for the struct field
     * @param [in] capacity the capacity.
     */
    void
    SetMaxCapacity(int64_t capacity);

    /**
     * @brief Set max capacity for the struct field
     * @param [in] capacity the capacity.
     */
    StructFieldSchema&
    WithMaxCapacity(int64_t capacity);

    /**
     * @brief Whether the struct field is nullable.
     * @return true if the field is nullable.
     */
    bool
    IsNullable() const;

    /**
     * @brief Set nullable for the struct field.
     * @param [in] nullable the nullable.
     */
    void
    SetNullable(bool nullable);

    /**
     * @brief Set nullable for the struct field.
     * @param [in] nullable the nullable.
     */
    StructFieldSchema&
    WithNullable(bool nullable);

    /**
     * @brief Extra key-value pair setting for this struct field.
     * @return the type params.
     */
    const std::map<std::string, std::string>&
    TypeParams() const;

    /**
     * @brief Set extra key-value pair setting for this struct field.
     * Note: this is a merge operation, existing keys are kept and not overwritten.
     * @param [in] params the params.
     */
    void
    SetTypeParams(const std::map<std::string, std::string>& params);

    /**
     * @brief Set extra key-value pair setting for this struct field.
     * Note: this is a merge operation, existing keys are kept and not overwritten.
     * @param [in] params the params.
     */
    void
    SetTypeParams(std::map<std::string, std::string>&& params);

    /**
     * @brief Add an extra key-value pair setting for this struct field.
     * Note: if the key already exists, the new value is ignored.
     * @param [in] key the key.
     * @param [in] val the val.
     */
    StructFieldSchema&
    AddTypeParam(const std::string& key, const std::string& val);

    /**
     * @brief Get sub fields of the struct field.
     * @return the fields.
     */
    const std::vector<FieldSchema>&
    Fields() const;

    /**
     * @brief Add a sub field for the struct field.
     * @param [in] field_schema the field schema.
     */
    StructFieldSchema&
    AddField(const FieldSchema& field_schema);

    /**
     * @brief Add a sub field for the struct field.
     * @param [in] field_schema the field schema.
     */
    StructFieldSchema&
    AddField(FieldSchema&& field_schema);

    /**
     * @brief Get external field mapping name.
     * @return the external field.
     */
    const std::string&
    ExternalField() const;

    /**
     * @brief Set external field mapping name.
     * @param [in] external_field the external field.
     */
    void
    SetExternalField(std::string external_field);

    /**
     * @brief Set external field mapping name.
     * @param [in] external_field the external field.
     */
    StructFieldSchema&
    WithExternalField(std::string external_field);

 private:
    std::string name_;
    std::string description_;
    int64_t capacity_{0};
    bool is_nullable_{false};

    std::map<std::string, std::string> type_params_;

    std::vector<FieldSchema> fields_;

    std::string external_field_;
};
}  // namespace milvus
